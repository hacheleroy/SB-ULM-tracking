"""New successor proposals from motion-conditioned categorical distributions."""

from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from . import cover_chain as cc
from .cover_chain import rev


def pool(g, frames, r):
    t = g["time"]
    n = len(t)
    a = np.vstack(frames)
    pos = a[:, :2] / r
    data = dict(time=t, pos=pos)
    _, _, back, front = rev.velocity(data, g["revision"])
    _, _, old, after = rev.velocity(data, g["physical"])
    motion = np.where(np.isfinite(back), back, np.nan_to_num(old))
    off = np.r_[0, np.cumsum(list(map(len, frames)))]
    parts = [g["i"] * n + g["j"]]
    trees = [cKDTree(x[:, :2] / r) for x in frames]
    for k in range(len(frames) - 1):
        u = np.arange(off[k], off[k + 1])
        for h in range(1, min(len(frames) - k, 5)):
            for center, degree in [(pos[u], 3), (pos[u] + h * motion[u], 2)]:
                d, j = trees[k + h].query(
                    center, k=degree, distance_upper_bound=4 + 3 * h
                )
                row, col = np.where(np.isfinite(d))
                parts.append(u[row] * n + off[k + h] + j[row, col])
    i, j = divmod(np.unique(np.concatenate(parts)), n)
    lag = t[j] - t[i]
    v = (pos[j] - pos[i]) / lag[:, None]
    norm = lambda x: np.sqrt((x * x).sum(1))
    speed = norm(v)

    def mismatch(x):
        dist = norm(v - x)
        return np.nan_to_num(np.log1p(dist), nan=1.0), np.isnan(dist)

    re = g["revision"][i] == j
    ph = g["physical"][i] == j
    c, d = mismatch(back[i])
    e, f = mismatch(front[j])
    left, _ = mismatch(old[i])
    right, _ = mismatch(after[j])

    def separated(q):
        best = np.full(n, np.inf)
        np.minimum.at(best, q, speed)
        return np.log1p(speed - best[q])

    amp = a[:, 3]
    x = np.column_stack(
        [
            np.ones(len(i)),
            re,
            ph,
            lag == 1,
            lag == 2,
            lag == 3,
            np.log1p(speed),
            speed.clip(0, 6),
            c,
            e,
            np.maximum(c, e),
            d,
            f,
            left,
            right,
            separated(i),
            separated(j),
            abs(amp[i] - amp[j]) * 5,
            np.minimum(amp[i], amp[j]) * 2,
            np.minimum(a[i, 2], a[j, 2]).clip(0, 6),
            (c + e) * (lag == 1),
            re * ph,
            (lag == 1) * abs(amp[i] - amp[j]) * 5,
        ]
    )
    return SimpleNamespace(
        i=i, j=j, x=x, old=re | ph, speed=speed, lag=lag, time=t, physical=g["physical"]
    )


def potential(z, ids, missing=False):
    # Symmetric conditional cross entropy. A zero-logit private null
    # is the labelled outcome whenever no true neighbour was retrieved.
    if missing:
        keep = ~z.old
        z = SimpleNamespace(i=z.i[keep], j=z.j[keep], x=z.x[keep], time=z.time)
    hit = cc.first(ids)[z.i] == z.j

    def fun(w):
        s = z.x @ w
        val = 2 * w @ w
        grad = 4 * w
        for idx in (z.i, z.j):
            m = np.zeros(len(z.time))
            np.maximum.at(m, idx, s)
            v = np.exp(s - m[idx])
            den = np.exp(-m) + np.bincount(idx, v, minlength=len(m))
            val += np.sum(m + np.log(den)) - s[hit].sum()
            grad += z.x.T @ (v / den[idx] - hit)
        return val, grad

    ans = minimize(
        fun,
        np.zeros(z.x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800},
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    return ans.x


def probabilities(z, w, missing=False):
    s = z.x @ w
    # Geometric mean of forward and reverse probabilities. Renormalizing
    # within a requested budget yields a distribution without replacement.
    p = np.ones(len(s))
    for idx in (z.i, z.j):
        v = np.exp(s.clip(-50, 50))
        if missing:
            v[z.old] = 0.0
        p *= v / (1 + np.bincount(idx, v)[idx])
    return np.sqrt(p)


def choose(score, n, rng=None):
    if not 0 <= n <= len(score):
        raise ValueError("Invalid budget")
    if n == 0:
        return np.empty(0, int)
    if rng is not None:
        score = score + rng.gumbel(size=len(score))
    return np.argpartition(score, -n)[-n:]


def shortlist(z, p, factor=1):
    return choose(p, min(int(z.old.sum()) * factor, len(p)))


def decode(z, p, keep, cut, solver):
    g = dict(i=z.i[keep], j=z.j[keep], time=z.time)
    fast = rev.mc.Fast(SimpleNamespace(**g), solver)
    return rev.assignment(g, fast, p[keep] - cut)


def tune(z, p, ids, gt, solver):
    trials = []
    for cut in (0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        q = decode(z, p, shortlist(z, p, 2), cut, solver)
        m = rev.combine([rev.metrics(vars(z), q, ids, gt)])
        trials.append(
            (sum(m[str(l)]["f1"] * w for l, w in [(1, 0.2), (4, 0.3), (8, 0.5)]), cut)
        )
    return max(trials)[1], trials


def audit(z, p, ids, gt, cut, solver, seed, extra):
    rng = np.random.default_rng(seed)
    y = cc.first(ids)
    hit = y[z.i] == z.j
    n = z.old.sum()

    def counts(a):
        return [int(len(a)), int(hit[a].sum()), int((hit[a] & ~z.old[a]).sum())]

    dist = -z.speed * z.lag
    res = {"union": counts(np.flatnonzero(z.old)), "pool": counts(np.arange(len(hit)))}
    decisions = {}
    for k in (1, 2):
        a = shortlist(z, p, k)
        res["learned" + str(k)] = counts(a)
        res["distance" + str(k)] = counts(choose(dist, len(a)))
        # Retain old links first, then spend any extra slots on nearest links.
        res["extend" + str(k)] = counts(choose(np.where(z.old, 1.0, dist), len(a)))
        res["random" + str(k)] = np.mean(
            [counts(choose(np.log(p), len(a), rng)) for _ in range(8)], 0
        ).tolist()
        for name, sel in [("learned" + str(k), a), ("union", np.flatnonzero(z.old))]:
            if name in decisions:
                continue
            q = decode(z, p, sel, cut, solver)
            decisions[name] = rev.metrics(vars(z), q, ids, gt)
    for factor in (1.25, 1.5, 2.0, 3.0, 4.0):
        budget = min(int(factor * n), len(p))
        for tag, score in [("nearest", dist), ("normal", p), ("missing", extra)]:
            a = choose(np.where(z.old, 2.0, score), budget)
            res[tag + str(factor)] = counts(a)
            if factor == 2.0:
                q = decode(z, p, a, cut, solver)
                decisions[tag] = rev.metrics(vars(z), q, ids, gt)
    return dict(
        budget=int(n), truth=int((y >= 0).sum()), coverage=res, decision=decisions
    )


def summary(rows):
    return dict(
        coverage={
            k: np.sum([b["coverage"][k] for b in rows], 0).tolist()
            for k in rows[0]["coverage"]
        },
        truth=sum(b["truth"] for b in rows),
        decision={
            k: rev.combine([b["decision"][k] for b in rows])
            for k in rows[0]["decision"]
        },
    )
