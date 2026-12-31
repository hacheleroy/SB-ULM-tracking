"""Conditional matching of many independent velocity mixtures with shared misses."""

import numpy as np
from functools import lru_cache


@lru_cache(None)
def subsets(n):
    masks = np.arange(1 << n)
    bit = 1 << np.arange(n)
    return [(masks[(masks & j) != 0], masks[(masks & j) != 0] ^ j) for j in bit], (
        (masks[:, None] & bit) == 0
    )


def partition(p, need=False):
    # D[k,S] sums assignments covering exactly S using the first k real peaks.
    # Unclaimed seeds take the miss atom at the end. p = (batch,seeds,classes).
    b, n, k = p.shape
    moves, miss = subsets(n)
    m = 1 << n
    z = np.zeros((m, b))
    z[0] = 1
    history = []
    for j in range(1, k):
        if need:
            history.append(z)
        tmp = z.copy()
        for i, (s, r) in enumerate(moves):
            tmp[s] += z[r] * p[:, i, j]
        z = tmp
    tail = np.ones_like(z)
    for i in range(n):
        tail[miss[:, i]] *= p[:, i, 0]
    total = (z * tail).sum(0)
    if not need:
        return total
    if np.any(total <= 0):
        raise ValueError("no compatible assignment")
    return total, history, tail, z


def marginals(p):
    total, history, adj, z = partition(p, True)
    b, n, k = p.shape
    moves, miss = subsets(n)
    q = np.zeros_like(p, dtype=float)
    for i in range(n):
        q[:, i, 0] = (z * adj)[miss[:, i]].sum(0)
    for j in range(k - 1, 0, -1):
        prev = adj.copy()
        for i, (s, r) in enumerate(moves):
            g = adj[s] * p[:, i, j]
            q[:, i, j] = (history[j - 1][r] * g).sum(0)
            prev[r] += g
        adj = prev
    return q / total[:, None, None]


def categorical(p, rng):
    u = rng.random(len(p)) * p.sum(1)
    return (u[:, None] >= np.cumsum(p, 1)).sum(1).clip(max=p.shape[1] - 1)


def paths(p, rng):
    # p = (batch, time, seeds, classes). Reverse the exact DP at each time.
    b, t, n, k = p.shape
    p = p.reshape(-1, n, k)
    total, history, tail, z = partition(p, True)
    mask = categorical((tail * z).T, rng)
    row = np.arange(len(mask))
    out = np.zeros((len(mask), n), int)
    bits = 1 << np.arange(n)
    for j in range(k - 1, 0, -1):
        h = history[j - 1]
        prev = mask[:, None] ^ bits
        mass = h[prev, row[:, None]] * p[:, :, j] * (prev < mask[:, None])
        a = categorical(np.column_stack([h[mask, row], mass]), rng) - 1
        ix = row[a >= 0]
        out[ix, a[ix]] = j
        mask[ix] ^= bits[a[ix]]
    assert not mask.any()
    return out.reshape(b, t, n)


def features(p):
    # Invariant to relabeling of seeds and peaks. No reference labels.
    n = p.shape[1]
    r = p[:, :, 1:]
    dots = r @ r.swapaxes(1, 2)
    i, j = np.triu_indices(n, 1)
    logs = np.log1p(-np.clip(dots[:, i, j], 0, 1 - 1e-14))
    load = r.sum(1)
    two = (r * r).sum(1)
    triples = (load**3 - 3 * load * two + 2 * (r**3).sum(1)).sum(1) / 6
    shared = dots.copy()
    shared[:, np.arange(n), np.arange(n)] = 0
    incident = ((shared.sum(2) ** 2 - (shared**2).sum(2)).sum(1)) / 2
    s = logs.sum(1)
    return np.column_stack(
        [
            s,
            (logs**2).sum(1),
            s * s,
            triples,
            incident,
            triples * s,
            incident * s,
            logs.min(1) * s,
        ]
    )


def exact_scores(p):
    b, t, n, k = p.shape
    z = partition(p.reshape(-1, n, k)).reshape(b, t)
    return np.log(z).sum(1)


def choose(fit, features, rng):
    # Each row holds K independent velocity vectors from the original law.
    loghat = features @ fit
    scale = loghat.max(1)
    y = np.exp(loghat - scale[:, None])
    j = categorical(y, rng)
    correction = np.log(y.mean(1)) + scale - loghat[np.arange(len(j)), j]
    return j, correction


def chain(log_ratio, u):
    # Independent MH on (pool, chosen index). Keep repeats on rejection.
    index = np.zeros(len(u), int)
    for i in range(1, len(u)):
        a = index[i - 1]
        index[i] = i if np.log(u[i]) < log_ratio[i] - log_ratio[a] else a
    return index


def sample_bridge(w, p, coef, rng, steps=128, pool=12, pins=()):
    """Velocity MH followed by exact backward sampling, including optional pins.

    w[anchor,velocity], p[anchor,velocity,time,class]. Pins are triples
    (anchor,time,class). Assume positive class probabilities for pinned peaks
    under all supported velocities, and positive miss mass elsewhere.
    """
    n, v, t, k = p.shape
    p = p.copy()
    occupied = set()
    seen = set()
    for a, h, c in pins:
        if not (0 <= a < n and 0 <= h < t and 0 <= c < k):
            raise ValueError("index")
        if (a, h) in seen or (c and (h, c) in occupied):
            raise ValueError("collision")
        if np.min(p[a, :, h, c]) <= 0:
            raise ValueError("unsupported pin")
        p[a, :, h] *= np.arange(k) == c
        seen.add((a, h))
        occupied.add((h, c))
    velocity = np.stack([rng.choice(v, (steps, pool), p=row) for row in w], -1)
    candidates = p[np.arange(n), velocity].transpose(0, 1, 3, 2, 4)
    f = features(candidates.reshape(-1, n, k)).reshape(steps, pool, t, -1).sum(2)
    j, corr = choose(coef, f, rng)
    chosen = candidates[np.arange(steps), j]
    idx = chain(exact_scores(chosen) + corr, rng.random(steps))
    return paths(chosen[idx], rng), velocity[np.arange(steps), j][idx]
