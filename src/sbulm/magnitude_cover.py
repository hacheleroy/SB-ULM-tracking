"""ULTRA-SR magnitude-only counterpart and budgeted association from frozen graphs."""

import json
from time import process_time_ns as clock
import numpy as np
from . import fragment_law as fl, long_returns as lr, ultra_sr as u
from .bridge_transfer import OUT


def histogram(raw):
    """Predict a masked grey level given two flanking pixels, with shrinkage."""
    bank = []
    for h in (2, 3, 4):
        counts = np.zeros((256, 16))
        for a, b, c in zip(raw, raw[h // 2 :], raw[h:]):
            key = 16 * (a.ravel() // 16) + (c.ravel() // 16)
            counts += np.bincount(
                key.astype(int) * 16 + b.ravel() // 16, minlength=4096
            ).reshape(256, 16)
        prior = (counts.sum(0) + 1) / (counts.sum() + 16)
        cond = (counts + 128 * prior) / (counts.sum(1, keepdims=True) + 128)
        bank.append(np.log(cond / prior).clip(-4, 4))
    return np.stack(bank)


def likelihood(bank, g, raw, frames, grid):
    i, j = g.i, g.j
    t = np.repeat(np.arange(len(frames)), np.diff(g.off))
    coords = ((np.vstack(frames)[:, :2] - grid[0]) / grid[1])[:, ::-1]
    h = t[j] - t[i]
    centre = coords[i] + (coords[j] - coords[i]) * ((h // 2) / h)[:, None]

    def read(s, xy):
        p = np.rint(xy).astype(int).clip(0, 511)
        return raw[s, p[:, 0], p[:, 1]].astype(int) // 16

    level = read(t, coords)
    m = read(t[i] + h // 2, centre)
    return bank[h - 2, 16 * level[i] + level[j], m]


def graphs(root, k, prepared=None):
    cfg, dev, test = u.prepare(root, k) if prepared is None else prepared
    prior = json.loads((OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    folder = root / "test_data" / ("net_002" if k == 1 else "net_001")
    for demo, (a, b), path in [
        (True, dev, folder),
        (False, test, root / "challenge_data" / f"simu{k}"),
    ]:
        raw, _, grid, r = u.load(path)
        if demo:
            bank = histogram(raw[::2]) + histogram(raw[1::2])
        parts = (
            [slice(i, None, 2) for i in (0, 1)]
            if demo
            else [slice(l, l + 128) for l in range(0, 500, 128)]
        )
        for sl in parts:
            frames = a[sl]
            off = np.r_[0, np.cumsum(list(map(len, frames)))]
            q, i, j, x = lr.gaps(frames, off, prior["gate"], r)
            g = fl.Graph(off, q, i, j, x)
            echo = likelihood(0.5 * bank, g, raw[sl], frames, grid)
            # Candidate construction and acoustic evidence precede all labels.
            ids = u.observations(frames, b[sl], r, False)[1]
            y = fl.labels(g, ids, b[sl])
            yield g, echo, y, ids, b[sl]


class Assignment:
    def __init__(self, g):
        self.a, self.i = np.unique(g.i, return_inverse=True)
        self.b, self.j = np.unique(g.j, return_inverse=True)
        self.n, self.m = len(self.a), len(self.b)
        self.key = self.i * self.m + self.j
        self.order = self.key.argsort()
        self.sorted = self.key[self.order]

    def pick(self, s):
        q = u.assign(self.n, self.m, self.i, self.j, s)
        src = np.flatnonzero(q >= 0)
        return self.order[np.searchsorted(self.sorted, src * self.m + q[src])]

    def ordered(self, s):
        # Each row takes the highest remaining positive utility.
        # Process rows in the original temporal order.
        rank = np.lexsort((-s, self.i))
        rank = rank[s[rank] > 0]
        taken = set()
        keep = []
        last = -1
        for index, a, b in zip(rank, self.i[rank], self.j[rank]):
            if a != last and b not in taken:
                keep.append(index)
                taken.add(b)
                last = a
        return np.asarray(keep, int)

    def draw(self, s, rng, ordered=False):
        z = s + rng.gumbel(size=len(s)) - rng.gumbel(size=self.n)[self.i]
        return (self.ordered if ordered else self.pick)(z)


def fit(demo, prior):
    # Initialize from demo-trained logistic scores. Learn the utility
    # residual by perturbed optimization on the same two demo sequences.
    w = np.asarray(prior["stitch_weights"])
    X = np.vstack([g.X for g, *_ in demo])
    scale = np.maximum(X.std(0), 0.2)
    scale[0] = 1
    inputs = [
        (Assignment(g), g.X / scale, g.X @ w, (n[g.i] == g.j).astype(float))
        for g, _, n, *_ in demo
    ]
    rng = np.random.default_rng(108)
    beta = np.zeros(len(w))
    hist = []
    for step in range(180):
        grad = 0.02 * beta
        for solver, x, s, y in inputs:
            z = solver.draw(s + x @ beta, rng)
            grad += (x[z].sum(0) - y @ x) / len(X)
        beta -= 0.9 * grad
        if step >= 90:
            hist.append(beta.copy())
    return w + np.mean(hist, 0) / scale


def calibrate(demo, w, amp):
    # Tune the link cost for the best gap F1 on the demos alone.
    data = [
        (Assignment(g), g.X @ w + amp * llr, n[g.i] == g.j, (n >= 0).sum())
        for g, llr, n, *_ in demo
    ]

    def f1(c):
        tp = den = 0
        for solver, z, y, count in data:
            v = solver.pick(z - c)
            tp += y[v].sum()
            den += len(v) + count
        return 2 * tp / max(den, 1)

    return float(max(np.arange(-6, 3.01, 0.25), key=f1))


def specs(demo, k):
    d = json.loads((OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    w = fit(demo, d)
    return dict(
        previous=(np.array(d["stitch_weights"]), 0.0, d["stitch_cut"]),
        joint=(w, 0.0, calibrate(demo, w, 0)),
        echo=(w, 1.0, calibrate(demo, w, 1.0)),
    )


def compile_solver(folder):
    import ctypes as ct
    import subprocess
    from pathlib import Path

    lib = Path(folder) / "utility.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("sparse_utility.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib.resolve())).match_util
    integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        integer,
        integer,
        np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
        integer,
        ct.c_int,
    ]
    fn.restype = None
    return fn


class Fast(Assignment):
    def __init__(self, g, fn):
        super().__init__(g)
        self.fn = fn
        self.off = np.r_[0, np.cumsum(np.bincount(self.i, minlength=self.n))].astype(
            "i"
        )
        self.col = self.j[self.order].astype("i")
        self.out = np.empty(self.n, "i")

    def pick(self, s, ordered=False):
        if s.shape != self.i.shape or not np.isfinite(s).all():
            raise ValueError("Invalid edge scores")
        self.fn(
            self.n,
            self.m,
            self.off,
            self.col,
            np.ascontiguousarray(s[self.order], dtype="d"),
            self.out,
            int(ordered),
        )
        return self.order[self.out[self.out >= 0]]

    def ordered(self, s):
        return self.pick(s, True)


def utility(solver, g, echo, spec, name):
    w, a, c = spec
    if name.endswith("shuffle"):
        echo = np.random.default_rng(108 + len(echo)).permutation(echo)
    s = g.X @ w + a * echo - c
    if name.startswith("density"):
        # Unit prior mass spread across alternatives on each side.
        s -= 0.5 * (
            np.log(np.bincount(solver.i)[solver.i])
            + np.log(np.bincount(solver.j)[solver.j])
        )
    return s


def calibrate_decode(demo, models, fn):
    thresholds = {}
    for name, (w, a, c) in models.items():
        bank = []
        for g, z, y, *_ in demo:
            solver = Fast(g, fn)
            s = utility(solver, g, z, (w, a, c), name)
            rng = np.random.default_rng(108)
            p = np.zeros(len(s))
            for _ in range(512):
                p[solver.draw(s, rng, name == "ordered")] += 1 / 512
            bank.append((solver, p, g.j == y[g.i], (y >= 0).sum()))

        def objective(cut):
            hit = count = 0
            for solver, p, y, n in bank:
                e = solver.pick(p - cut)
                hit += y[e].sum()
                count += n + len(e)
            return 2 * hit / max(count, 1)

        thresholds[name] = float(max(np.arange(0.025, 0.81, 0.025), key=objective))
    return thresholds


def budget(g, llr, solver, spec, cut, name, seed, ms):
    # Same CPU deadline for every method, starting with a common feature graph.
    # Only fully decoded checkpoints inside the limit are eligible.
    t = clock()
    limit = round(ms * 1e6)
    rng = np.random.default_rng(seed)
    ordered = name == "ordered"
    s = utility(solver, g, llr, spec, name)
    hits = np.zeros(len(s))
    accepted = None
    draws = 0
    while True:
        for _ in range(2):
            hits[solver.draw(s, rng, ordered)] += 1
            draws += 1
        p = hits / draws
        e = solver.pick(p - cut)
        elapsed = clock() - t
        if elapsed > limit:
            break
        accepted = p, e, draws, elapsed / 1e6
    if accepted is None:
        raise RuntimeError("No complete checkpoint")
    return accepted


def assess(block, p, e):
    g, _, y, ids, truth = block
    q = g.q.copy()
    q[g.i[e]] = g.j[e]
    if len(np.unique(q[q >= 0])) != (q >= 0).sum():
        raise AssertionError("Repeated target")
    eligible = np.unique(g.i)
    hit = y[g.i] == g.j
    stop = 1 - np.bincount(g.i, p, minlength=len(q))
    target = stop.copy()
    target[g.i[hit]] = p[hit]
    bs = (1 - 2 * target[eligible] + stop[eligible] ** 2).sum() + p @ p
    row = dict(
        tails=len(eligible),
        positive=int(hit.sum()),
        expected=p.sum(),
        sse=bs,
        selected=len(e),
        matched=int(hit[e].sum()),
    )
    labels = np.concatenate(ids)
    t = np.repeat(np.arange(len(ids)), np.diff(g.off))
    cur = np.arange(len(labels))
    for h in range(1, 65):
        ix = np.flatnonzero((cur >= 0) & (t[cur] < t + h))
        cur[ix] = q[cur[ix]]
        if h in (8, 32, 64):
            ix = np.flatnonzero((cur >= 0) & (t[cur] == t + h))
            tp = ((labels[ix] >= 0) & (labels[ix] == labels[cur[ix]])).sum()
            den = sum(
                len(u.links(a[:, 0], b[:, 0])[0]) for a, b in zip(truth, truth[h:])
            )
            row["lag" + str(h)] = [int(tp), len(ix), den]
    return row


def summarize(blocks):
    r = {k: np.sum([b[k] for b in blocks], axis=0) for k in blocks[0]}
    return dict(
        brier=r["sse"] / r["tails"],
        expected=r["expected"],
        positive=int(r["positive"]),
        draws=r["draws"] / len(blocks),
        ms=r["ms"] / len(blocks),
        **{
            "f" + str(h): 2 * v[0] / max(1, v[1] + v[2])
            for h in [8, 32, 64]
            for v in [r["lag" + str(h)]]
        },
    )


def run(seq, k, fn):
    demo = [next(seq), next(seq)]
    methods = specs(demo, k)
    methods["ordered"] = methods["joint"]
    methods["shuffle"] = methods["echo"]
    methods["density"] = (methods["joint"][0], 0.0, 0.0)
    methods["density_echo"] = (methods["joint"][0], 1.0, 0.0)
    cuts = calibrate_decode(demo, methods, fn)
    methods["density_shuffle"] = methods["density_echo"]
    cuts["density_shuffle"] = cuts["density_echo"]
    cuts["shuffle"] = cuts["echo"]
    ms = 40 if k == 1 else 600
    records = []
    for idx, block in enumerate(seq):
        g, z, y, ids, truth = block
        solver = Fast(g, fn)
        entry = {}
        for name, (w, a, c) in methods.items():
            # Unperturbed point decisions give the earlier reference too.
            if name in ("joint", "echo", "previous"):
                e = solver.pick(g.X @ w + a * z - c)
                ind = np.zeros(len(g.i))
                ind[e] = 1
                entry[name + "_point"] = dict(assess(block, ind, e), draws=0, ms=0)
        for seed in range(3):
            for name in np.random.default_rng(108 + seed + idx).permutation(
                list(methods)
            ):
                p, e, n, t = budget(
                    g,
                    z,
                    solver,
                    methods[name],
                    cuts[name],
                    name,
                    10800 + idx * 10 + seed,
                    ms,
                )
                entry[f"{name}_{seed}"] = dict(assess(block, p, e), draws=n, ms=t)
        records.append(entry)
    results = {key: summarize([r[key] for r in records]) for key in records[0]}
    return dict(limit=ms, methods=methods, cuts=cuts, blocks=records, summary=results)
