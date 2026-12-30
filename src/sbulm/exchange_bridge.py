"""Conditional multi-track generator preserving connectivity on frozen tracks."""

import numpy as np
from scipy.special import expit
from . import track_persistence as tp, policy_study as ps
from .path_objective import budget


def components(q):
    # A forward cover is acyclic, so the last detection names each fragment.
    dst = np.where(q >= 0, q, np.arange(len(q)))
    for _ in range(len(q).bit_length() + 1):
        nxt = dst[dst]
        if np.array_equal(dst, nxt):
            return dst
        dst = nxt
    raise ValueError("Input is not a path cover")


def race(q, root, i, j, p, rng):
    # One shared clock per eligible cross-track edge. Each fragment,
    # whether a source or a destination, may win at most one pairing.
    free = np.ones(len(q), bool)
    free[q[q >= 0]] = False
    ready = (q[i] < 0) & free[j] & (root[i] != root[j]) & (p > 0)
    a, b = i[ready], j[ready]
    time = rng.exponential(size=len(a)) / p[ready]
    last = components(q)
    best = np.full(len(q), np.inf)
    np.minimum.at(best, a, time)
    np.minimum.at(best, last[b], time)
    winner = (time == best[a]) & (time == best[last[b]])
    return a[winner], b[winner], time[winner]


def merge(q, race_result, exposure):
    i, j, t = race_result
    use = t < exposure
    z = q.copy()
    z[i[use]] = j[use]
    return z


def setup(data, p, models, fn, solver):
    z, g = data[:2]
    prior, weights = models
    q = tp.cover(g, prior["models"]["adaptive"], fn, solver)
    d = tp.decompose(g, q)
    x, off, eta = tp.calibrated_parameters(d, g, q, prior, fn)
    lock = expit(off + x @ weights)
    keep = budget(z, p)
    return q, d, eta, lock, z.i[keep], z.j[keep], p[keep]


def proposals(state, n, seed):
    q, d, eta, lock, i, j, p = state
    rng = np.random.default_rng(seed)
    for _ in range(n):
        base = tp.draw(q, d, eta, lock, rng)
        yield base, race(base, d["root"], i, j, p, rng)


def conditional(state, n, seed, exposure, start, end):
    """Reject covers that miss the two anchors. Yield all paths jointly."""
    if start == end:
        raise ValueError("Choose distinct anchors")
    for base, events in proposals(state, n, seed):
        q = merge(base, events, exposure)
        if int(components(q)[start]) == int(components(q)[end]):
            yield q


def truth(ids, h):
    # One class per detection in the destination frame and one no-match class.
    offsets = np.r_[0, np.cumsum(list(map(len, ids)))]
    y = np.full(offsets[-1 - h], -1)
    for t, src in enumerate(ids[:-h]):
        dst = ids[t + h]
        k = np.flatnonzero((src >= 0) & np.isin(src, dst))
        order = dst.argsort()
        y[offsets[t] + k] = offsets[t + h] + order[np.searchsorted(dst[order], src[k])]
    return y


def endpoints(t, q, lags):
    # Binary lifting along a path, including possible skipped detections.
    steps = [q]
    while len(steps) < max(lags).bit_length():
        old = steps[-1]
        steps.append(np.where(old >= 0, old[old], -1))
    for h in lags:
        start = np.arange(np.searchsorted(t, len_times(t) - h))
        u = start.copy()
        goal = t[start] + h
        for nxt in reversed(steps[: h.bit_length()]):
            v = nxt[u]
            take = (v >= 0) & (t[v] <= goal)
            u[take] = v[take]
        yield np.where(t[u] == goal, u, -1).astype("i")


def len_times(t):
    return int(t[-1] + 1)


def score(samples, y):
    # Sum of squared class probabilities from distinct draws only.
    # Pair adjacent independent draws for the collision term.
    m = len(samples)
    if m % 2:
        raise ValueError("Even sample count required")
    collision = (samples[::2] == samples[1::2]).sum()
    hit = (samples == y).sum()
    return [
        len(y),
        float(len(y) + (2 * int(collision) - 2 * int(hit)) / m),
        float((samples >= 0).sum() / m),
        float(((samples == y) & (y >= 0)).sum() / m),
        int((y >= 0).sum()),
    ]


def evaluate(state, data, n, seed, levels, lags):
    z, g, ids, gt = data
    q, d, eta, lock, i, j, p = state
    t = z.time
    ys = [truth(ids, h) for h in lags]
    if levels[0] != 0.0:
        raise ValueError("First level must be the coupled baseline")
    keys = [str(x) for x in levels]
    out = {key: [np.empty((n, len(y)), "i") for y in ys] for key in keys}
    changes = np.zeros((len(levels), 5))
    labels = np.concatenate(ids)
    for draw, (base, events) in enumerate(proposals(state, n, seed)):
        for idx, (key, x) in enumerate(zip(keys, levels)):
            # Negative exposure is an ablation: delete only accepted
            # revisions of an existing successor, without re-running the race.
            v = merge(base, events, abs(x))
            if x < 0:
                remove = (q >= 0) & (base < 0)
                v[remove] = -1
            if np.bincount(v[v >= 0]).max(initial=0) > 1:
                raise AssertionError("Collision")
            a, b, clock = events
            sel = (clock < abs(x)) & ((x >= 0) | (q[a] < 0))
            a, b = a[sel], b[sel]
            reassigned = q[a] >= 0
            ok = (labels[a] >= 0) & (labels[a] == labels[b])
            changes[idx] += [
                len(a),
                ok.sum(),
                reassigned.sum(),
                (ok & reassigned).sum(),
                np.sum(reassigned & (labels[a] >= 0) & (labels[a] == labels[q[a]])),
            ]
            for k, u in enumerate(endpoints(t, v, lags)):
                if idx:
                    # New paths between different roots must not alter the
                    # pre-existing same-root pair events, even on skipped lags.
                    same = (u >= 0) & (d["root"][u] == d["root"][: len(u)])
                    if not np.array_equal(np.where(same, u, -1), out[keys[0]][k][draw]):
                        raise AssertionError("Lost coupling")
                out[key][k][draw] = u
    return {
        key: dict(
            changes=(changes[idx] / n).tolist(),
            scores={str(h): score(a, y) for h, a, y in zip(lags, out[key], ys)},
        )
        for idx, key in enumerate(keys)
    }


def tune(state, data, k):
    levels = [0.0, 0.25, 1.0, 4.0, 16.0]
    lags = (1, 4, 8, 16)
    table = evaluate(state, data, 64, 12100 + k, levels, lags)

    def loss(x):
        return np.mean([v[1] / v[0] for v in table[str(x)]["scores"].values()])

    return min(levels, key=loss), table


def combine(blocks):
    results = {}
    for key in blocks[0]:
        scores = {}
        for h in blocks[0][key]["scores"]:
            n, se, p, hit, total = np.sum([r[key]["scores"][h] for r in blocks], 0)
            scores[h] = dict(
                n=int(n),
                brier=se / n,
                f1=2 * hit / (p + total),
                hit=hit,
                pred=p,
                truth=total,
            )
        results[key] = dict(
            changes=np.sum([r[key]["changes"] for r in blocks], 0).tolist(),
            scores=scores,
        )
    return results
