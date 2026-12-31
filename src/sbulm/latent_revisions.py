"""Repeated successor changes in complete covers of controlled IQ scenes."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
from .capture_model import movie
from .retention_law import OUT

H = np.array([1, 2, 4, 8])
T = 12
BUBBLES = 8
# Cap changes per resulting path, additive continuation logit, noise scale.
BANK = [
    (1, 0, 0.65),
    (12, 0, 0.65),
    (12, -2, 0.65),
    (12, 2, 0.65),
    (12, 4, 1.1),
    (12, 1, 1.6),
    (12, 5, 0.35),
]
DRAWS = 24


def scene(tiles, psf, rng, i):
    # Each snapshot is four native frames apart. No coordinates or identities
    # are passed to the sampler. The background can contain unrelated echoes.
    n = BUBBLES
    phi = rng.uniform(0, 2 * np.pi, n)
    vel = rng.uniform(0.68, 1.24, (n, 1)) * np.c_[np.sin(phi), np.cos(phi)]
    centre = rng.uniform(8, 16, (n, 2))
    pos = centre + (np.arange(T)[:, None, None] - 5.5) * vel
    pos += np.cumsum(rng.normal(0, 0.12, pos.shape), axis=0)
    birth = rng.choice([0, 0, 0, 1, 2, 3], n)
    death = birth + rng.geometric(rng.choice([0.022, 0.11], n))
    live = (np.arange(T)[:, None] >= birth) & (np.arange(T)[:, None] < death)
    bright = np.ones((T, n), bool)
    for j in range(1, T):
        bright[j] = rng.random(n) < np.where(bright[j - 1], 0.86, 0.50)
    phase = rng.uniform(-np.pi, np.pi, n) + np.arange(T)[:, None] * rng.uniform(
        -0.8, 0.8, n
    )
    phase += np.cumsum(rng.normal(0, 0.18, (T, n)), axis=0)
    amp = (
        live * rng.uniform(8, 14, n) * np.where(bright, 1.0, 0.23) * np.exp(1j * phase)
    )
    field = tiles[i % 64, 48::4].copy()
    loc = np.floor(pos).astype(int)
    frac = pos - loc
    # Sum complex, subpixel-shifted empirical responses before peak detection.
    board = np.pad(field, ((0, 0), (5, 5), (5, 5)))
    for j, k in zip(*np.where(live)):
        z, x = loc[j, k] + 1
        for a, w in enumerate([1 - frac[j, k, 0], frac[j, k, 0]]):
            for b, u in enumerate([1 - frac[j, k, 1], frac[j, k, 1]]):
                board[j, z + a : z + a + 9, x + b : x + b + 9] += (
                    w * u * amp[j, k] * psf
                )
    field = board[:, 5:-5, 5:-5]
    signal = abs(field)
    peaks = (signal == maximum_filter(signal, (1, 3, 3))) & (signal > 4)
    data = []
    seen = np.zeros_like(live)
    for j in range(T):
        xy = np.argwhere(peaks[j])
        iq = field[j][peaks[j]]
        order = np.argsort(-abs(iq))[:12]
        xy, iq = xy[order], iq[order]
        valid = np.flatnonzero(live[j])
        d = cdist(xy, pos[j, valid])
        rows, cols = linear_sum_assignment(np.where(d <= 1.35, d, 1e3))
        good = d[rows, cols] <= 1.35
        tag = np.full(len(xy), -1)
        tag[rows[good]] = valid[cols[good]]
        seen[j, valid[cols[good]]] = True
        data.extend(zip([j] * len(xy), xy, iq, tag))
    t, xy, iq, label = map(np.asarray, zip(*data))
    return t, xy, iq, label, live, seen


def scenes(root, k, count):
    tiles, psf = movie(root, k)
    rng = np.random.default_rng(123000 + k)
    return [scene(tiles, psf, rng, i) for i in range(count)]


def fit_capture(batch):
    # Two live states (missed / detected) and absorbing disappearance.
    counts = np.ones((2, 3))
    for *_, a, s in batch:
        for u in range(2):
            at = a[:-1] & (s[:-1] == u)
            np.add.at(counts[u], np.where(a[1:], s[1:].astype(int), 2)[at], 1)
    return counts / counts.sum(1, keepdims=True)


def gap_mass(m):
    # Next detection after any number of consecutive live misses.
    return np.r_[0, m[1, 1], m[1, 0] * m[0, 0] ** np.arange(T - 2) * m[0, 1]]


def graph(t, xy, iq, m):
    lag = t[None, :] - t[:, None]
    dist = cdist(xy, xy)
    a, b = np.where((lag >= 1) & (lag <= 6) & (dist <= 1.5 + 1.4 * lag))
    h = lag[a, b]
    ph = np.angle(iq[b] * iq[a].conj())
    mag = np.log(abs(iq))
    f = np.column_stack(
        [
            np.ones(len(a)),
            dist[a, b] / h,
            abs(dist[a, b] - h) / np.sqrt(h),
            np.cos(ph),
            np.cos(ph) / h,
            abs(mag[b] - mag[a]),
            np.minimum(mag[a], mag[b]),
            np.log(h),
        ]
    )
    return a, b, f, np.log(gap_mass(m)[h])


def train(batch, m):
    X, Y, P = [], [], []
    for t, xy, iq, tag, *_ in batch:
        a, b, f, lp = graph(t, xy, iq, m)
        target = np.full(len(t), -1)
        for k in range(BUBBLES):
            ind = np.flatnonzero(tag == k)
            target[ind[:-1]] = ind[1:]
        X.append(f)
        Y.append(target[a] == b)
        P.append(lp)
    x, y, p = map(np.concatenate, (X, Y, P))

    def loss(w):
        logit = x @ w + p
        return (
            np.sum(np.logaddexp(0, logit) - logit * y) + w @ w,
            x.T @ (expit(logit) - y) + 2 * w,
        )

    r = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def cover(n, a, b, s):

    # Each source can stop independently.
    cost = np.zeros((n, 2 * n))
    cost[:, :n] = 1e6
    cost[a, b] = -s
    _, q = linear_sum_assignment(cost)
    return np.where(q < n, q, -1)


def restrict(q, base, limit):
    # A path may make at most limit departures from its initial successor map.
    # Suppress excess edges, then count afresh in the disconnected suffix.
    out = q.copy()
    count = np.zeros(len(q), int)
    for i, j in enumerate(q):
        if j < 0:
            continue
        n = count[i] + int(j != base[i])
        if n > limit:
            out[i] = -1
        else:
            count[j] = n
    return out


def endpoints(t, qs):
    # Walk forward to the first detection on or beyond each horizon.
    u = np.broadcast_to(np.arange(len(t)), qs.shape)
    at = np.arange(len(qs))[:, None]
    answers = []
    for h in H:
        for _ in range(int(h)):
            jump = (u >= 0) & (t[u] < t + h)
            u = np.where(jump, qs[at, u], u)
            if not jump.any():
                break
        answers.append(np.where((u >= 0) & (t[u] == t + h), u, -1))
    return np.stack(answers, axis=1)


def generate(obs, m, w, seed):
    t, xy, iq = obs
    a, b, f, lp = graph(*obs, m)
    s = f @ w + lp
    near = t[b] - t[a] == 1
    base = cover(len(t), a[near], b[near], s[near])
    rng = np.random.default_rng(seed)
    noise = rng.gumbel(size=(DRAWS, len(a))) - 0.577215665
    draws = [np.tile(base, (DRAWS, 1))]
    for limit, bias, temp in BANK:
        q = np.array([cover(len(t), a, b, s + bias + temp * z) for z in noise])
        if limit < T:
            q = np.array([restrict(r, base, limit) for r in q])
        draws.append(q)
    # Matched single-change versions of every unrestricted proposal.
    for q in draws[3 : len(BANK) + 1]:
        draws.append(np.array([restrict(r, base, 1) for r in q]))
    return np.array(draws)


def conditioned(draws, weights, i, j):
    """Condition the finite cover distribution on a specified connection."""
    masses = np.repeat(weights, draws.shape[1]) / draws.shape[1]
    q = draws.reshape(-1, draws.shape[-1])
    u = np.full(len(q), i)
    for _ in range(T):
        u = np.where((u >= 0) & (u < j), q[np.arange(len(q)), u], u)
    prob = masses * (u == j)
    if not prob.sum():
        raise ValueError("Unsupported anchor pair")
    return q, prob / prob.sum()


def statistics(data, m, w, seed):
    t, xy, iq, ids, *_ = data
    q = generate((t, xy, iq), m, w, seed)
    n = len(t)
    dest = endpoints(t, q.reshape(-1, n)).reshape(len(q), DRAWS, len(H), n)
    rows = []
    for k, h in enumerate(H):
        N = np.searchsorted(t, T - h)
        y = np.full(N, -1)
        valid = np.where(
            (ids[:N, None] == ids[None, :])
            & (ids[:N, None] >= 0)
            & (t[None, :] == t[:N, None] + h)
        )
        y[valid[0]] = valid[1]
        p = dest[:, :, k, :N]
        # Remap destination indices to within-frame classes, plus no match.
        offset = np.searchsorted(t, t[:N] + h)

        def cls(v):
            return np.where(v < 0, 0, 1 + v - offset)

        mass = np.zeros((len(q), N, 13))
        np.add.at(
            mass, (np.arange(len(q))[:, None, None], np.arange(N), cls(p)), 1 / DRAWS
        )
        r = mass - np.eye(13)[cls(y)]
        err = r.reshape(len(q), -1)
        change = (q >= 0) & (q != q[:1])
        # Counts along the actual sampled path from source to destination.
        a = np.broadcast_to(np.arange(N), q.shape[:2] + (N,))
        used = np.zeros_like(a)
        replacements = np.zeros_like(a)
        ix = np.arange(len(q))[:, None, None], np.arange(DRAWS)[None, :, None]
        for _ in range(h):
            move = (a >= 0) & (t[a] < t[:N] + h)
            used += move * change[ix + (a,)]
            replacements += move * (change & (q[:1] >= 0))[ix + (a,)]
            a = np.where(move, q[ix + (a,)], a)
        rows.append(
            dict(
                n=N,
                truth=(y >= 0).sum(),
                brier=err @ err.T,
                binary=r[:, :, 0] @ r[:, :, 0].T,
                pred=(p >= 0).sum((1, 2)) / DRAWS,
                hit=((p >= 0) & (p == y)).sum((1, 2)) / DRAWS,
                two_replaced=((p >= 0) & (replacements >= 2)).sum((1, 2)) / DRAWS,
                two_correct=((p >= 0) & (replacements >= 2) & (p == y)).sum((1, 2))
                / DRAWS,
                multi=((p >= 0) & (used >= 2)).sum((1, 2)) / DRAWS,
            )
        )
    return rows


def aggregate(batch, m, w, k):
    out = []
    for i, data in enumerate(batch):
        rows = statistics(data, m, w, k * 10000 + i + 124000)
        if not i:
            out = rows
        else:
            for r, s in zip(out, rows):
                for a in s:
                    r[a] += s[a]
    return out


def mixture(rows, penalty, cap=False):
    # One draw chooses a generator globally, shared by all sources/horizons.
    a = np.mean(
        [
            (r["brier"] + r["binary"]) / r["n"]
            + penalty
            * (h / 8) ** 2
            * np.outer(r["pred"] - r["truth"], r["pred"] - r["truth"])
            / r["n"] ** 2
            for r, h in zip(rows, H)
        ],
        0,
    )
    select = (
        [0, 1, *range(len(BANK) + 1, len(a))] if cap else [0, *range(2, len(BANK) + 1)]
    )
    full = np.zeros(len(a))
    a = a[np.ix_(select, select)]
    n = len(a)
    res = minimize(
        lambda x: x @ a @ x,
        np.ones(n) / n,
        jac=lambda x: 2 * a @ x,
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
        method="SLSQP",
        tol=1e-11,
    )
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x.clip(0)
    full[select] = x / x.sum()
    return full


def report(rows, v):
    out = []
    for r in rows:
        n = r["n"]
        pred = r["pred"] @ v
        out.append(
            dict(
                n=int(n),
                truth=r["truth"] / n,
                pred=pred / n,
                gap=abs(pred - r["truth"]) / n,
                brier=v @ r["brier"] @ v / n,
                binary=v @ r["binary"] @ v / n,
                f1=2 * (r["hit"] @ v) / (pred + r["truth"]),
                two_replaced=r["two_replaced"] @ v,
                two_correct=r["two_correct"] @ v,
                multi=(r["multi"] @ v) / max(pred, 1e-12),
            )
        )
    return out


def run(root, test):
    trainset = sum([scenes(root, k, 128) for k in (10, 11)], [])
    m = fit_capture(trainset)
    w = train(trainset, m)
    print(m, w, flush=True)
    dev = aggregate(scenes(root, 12, 128), m, w, 12)
    spec = dict(zip(["initial", "one", "multiple"], np.eye(len(dev[0]["pred"]))[:3]))
    spec.update(
        proper=mixture(dev, 0),
        single_fit=mixture(dev, 100, True),
        calibrated=mixture(dev, 100),
    )
    v = spec["calibrated"]
    spec["same_weights"] = np.r_[
        v[0], v[2], np.zeros(len(BANK) - 1), v[3 : len(BANK) + 1]
    ]
    print(spec, flush=True)
    result = dict(
        bank=BANK,
        lags=(4 * H).tolist(),
        capture=m.tolist(),
        edge=w.tolist(),
        models={key: v.tolist() for key, v in spec.items()},
        movies={},
    )
    for k in test:
        rows = aggregate(scenes(root, k, 64), m, w, k)
        scores = {key: report(rows, v) for key, v in spec.items()}
        print(
            k,
            np.round(
                [
                    [r[-1][key] for key in ("truth", "pred", "brier", "f1", "multi")]
                    for r in scores.values()
                ],
                4,
            ),
            flush=True,
        )
        result["movies"][str(k)] = scores
        (OUT / "latent_revisions.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    from .gap_transfer import acquire
    from .residual_bridge import TEST

    root = Path(sys.argv[1])
    acquire(root)
    run(root, TEST)
