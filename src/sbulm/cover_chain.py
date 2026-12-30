"""Adaptive revision and exact restricted path-cover sampling."""

import ctypes as ct
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from . import revise as rev


def compile_chain(folder):
    path = Path(folder).resolve() / "chain.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    f = ct.CDLL(str(path)).chain
    arr = lambda kind: np.ctypeslib.ndpointer(dtype=kind, flags="C_CONTIGUOUS")
    f.argtypes = [
        ct.c_int,
        arr("i"),
        arr("i"),
        arr("d"),
        arr("d"),
        ct.c_int,
        ct.c_int,
        arr("B"),
    ]
    f.restype = ct.c_double
    return f


def neighbour(i):
    idx = np.argsort(i)
    a = i[idx]
    pairs = np.flatnonzero(a[:-1] == a[1:])
    if np.any(np.diff(pairs) == 1):
        raise ValueError("Degree exceeds two")
    ans = np.full(len(i), -1, "i")
    ans[idx[pairs]] = idx[pairs + 1]
    ans[idx[pairs + 1]] = idx[pairs]
    return ans


class Chain:
    def __init__(self, i, j, fn):
        self.a, self.b = neighbour(i), neighbour(j)
        if np.any((self.a >= 0) & (self.a == self.b)):
            raise ValueError("Duplicate edge")
        self.fn = fn

    def infer(self, score, draws=0, seed=114):
        s = np.ascontiguousarray(score, "d")
        if (
            s.shape != self.a.shape
            or not np.isfinite(s).all()
            or draws * s.size >= 2**31
        ):
            raise ValueError("Invalid inputs")
        p = np.empty_like(s)
        z = np.empty((draws, s.size), "B")
        logz = self.fn(len(s), self.a, self.b, s, p, draws, seed, z)
        return logz, p, z.view(bool)


def candidates(g, pars, solver):
    old = g["physical"]
    graph = SimpleNamespace(i=g["i"], j=g["j"])
    fast = rev.mc.Fast(graph, solver)
    neural = rev.assignment(g, fast, g["score"])
    # Both demo selections in adjacent_revision.json have zero field weight.
    bias, anchor, vel, field = pars
    if field:
        raise ValueError("Expected zero local flow coefficient")
    x, t, i, j = g["pos"], g["time"], g["i"], g["j"]
    s = g["score"].clip(-6, 8)
    h = t[j] - t[i]
    v = (x[j] - x[i]) / h[:, None]

    def consistency(q):
        _, _, back, front = rev.velocity(g, q)

        def f(z):
            return np.nan_to_num(1 - np.log1p(((v - z) ** 2).sum(1) / 0.25)).clip(-3, 1)

        return f(back[i]), f(front[j])

    u, w = consistency(neural)
    new = rev.assignment(
        g, fast, s + bias + anchor * (old[i] == j) + 0.5 * vel * (u + w)
    )
    idx = (old[i] == j) | (new[i] == j)
    a, b = consistency(old)

    def margin(src):
        high = np.zeros(len(t))
        np.maximum.at(high, src, s)
        return s[idx] - high[src[idx]]

    i0, j0 = i[idx], j[idx]
    ph = old[i0] == j0
    re = new[i0] == j0
    cols = [
        np.ones(len(i0)),
        ph,
        re,
        neural[i0] == j0,
        s[idx],
        margin(i),
        margin(j),
        h[idx] == 1,
        h[idx] == 2,
        h[idx] / 4,
        np.log1p(np.linalg.norm(v[idx], axis=1)),
        u[idx],
        w[idx],
        a[idx],
        b[idx],
        np.minimum(u[idx], w[idx]),
        np.minimum(a[idx], b[idx]),
        old[i0] < 0,
        new[i0] < 0,
    ]
    return dict(i=i0, j=j0, time=t, physical=old, revision=new, x=np.column_stack(cols))


def first(ids):
    # Evaluation labels only. Next detected location within four frames.
    off = np.r_[0, np.cumsum(list(map(len, ids)))]
    y = np.full(off[-1], -1)
    for t, src in enumerate(ids):
        for h in range(min(4, len(ids) - 1 - t), 0, -1):
            dst = ids[t + h]
            k = np.flatnonzero((src >= 0) & np.isin(src, dst))
            o = dst.argsort()
            y[off[t] + k] = off[t + h] + o[np.searchsorted(dst[o], src[k])]
    return y


def fit(data, fn):
    items = []
    for g, ids, gt in data:
        i, j = g["i"], g["j"]
        items.append((Chain(i, j, fn), g["x"], first(ids)[i] == j))

    def loss(beta):
        f = 2 * beta @ beta
        grad = 4 * beta
        for chain, x, y in items:
            s = x @ beta
            z, p, _ = chain.infer(s)
            f += z - y @ s
            grad += x.T @ (p - y)
        return f, grad

    ans = minimize(
        loss,
        np.zeros(items[0][1].shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    return ans.x


def decide(g, p, cut, fn):
    solver = rev.mc.Fast(SimpleNamespace(i=g["i"], j=g["j"]), fn)
    return rev.assignment(g, solver, p - cut)


def tune(data, coef, fn, solver):
    bank = []
    for g, ids, gt in data:
        p = Chain(g["i"], g["j"], fn).infer(g["x"] @ coef)[1]
        bank.append((g, p, ids, gt))
    trials = []
    for cut in [0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        agg = rev.combine(
            [
                rev.metrics(g, decide(g, p, cut, solver), ids, gt)
                for g, p, ids, gt in bank
            ]
        )
        score = sum(
            agg[str(lag)]["f1"] * w for lag, w in [(1, 0.2), (4, 0.3), (8, 0.5)]
        )
        trials.append((score, cut))
    return max(trials)[1], trials
