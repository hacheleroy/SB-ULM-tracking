"""ULTRA-SR simulations. Learn on short demos only, evaluate both full movies."""

from pathlib import Path
import json, subprocess, sys
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.optimize import minimize
import ctypes as ct
import tempfile
import torch
from .budget_control import Joint, OUT, coefficients
from .budget_control import (
    bp,
    compile_control,
    REPEATS,
    context,
    predict,
    transport,
    terms,
    long_pairs,
    DRAWS,
)


def load(folder):
    m = loadmat(folder / "metadata.mat", simplify_cells=True)
    p = m["PxSet"]
    f = m["SimSet"]["centre_frequency"]
    nt = m["ImSet"]["Nt"]
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(next(folder.glob("*.avi"))),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-threads",
            "1",
            "-",
        ]
    )
    frames = np.frombuffer(data, "u1").reshape(nt, 512, 512)
    gt = np.loadtxt(folder / "gt_scat_inside.txt", delimiter=",", usecols=(0, 1, 2, 4))
    start = 0 if nt == 20 else 1
    truth = [gt[gt[:, 0] == i, 1:] * [1, 1000, 1000] for i in range(start, start + nt)]
    grid = np.array([[p["mapX"][0], p["mapZ"][0]], [p["dx"], p["dz"]]]) * 1000
    return frames, truth, grid, 770000 / f


def detect(frames, grid, r, scale):
    origin, step = grid
    for frame in frames:
        y = gaussian_filter(
            frame.astype(float), np.maximum(0.65, r * scale / step[::-1])
        )
        # Local axial noise floor estimated across the aperture.
        mu = gaussian_filter(y.mean(1), 10)
        sd = np.sqrt(np.maximum(gaussian_filter((y * y).mean(1), 10) - mu**2, 1))
        v, u = np.where((y == maximum_filter(y, 3)) & (y >= (mu + 1.0 * sd)[:, None]))
        ok = (v > 0) & (u > 0) & (v < 511) & (u < 511)
        v, u = v[ok], u[ok]
        h = y[v, u]

        def shift(a, b):
            return np.clip(0.5 * (b - a) / np.maximum(2 * h - a - b, 1e-8), -0.5, 0.5)

        xy = origin + step * np.column_stack(
            [u + shift(y[v, u - 1], y[v, u + 1]), v + shift(y[v - 1, u], y[v + 1, u])]
        )
        yield np.column_stack([xy, (h - mu[v]) / sd[v], h / 255])


def edges(a, b, gate):
    d = cKDTree(a[:, :2]).sparse_distance_matrix(
        cKDTree(b[:, :2]), gate, output_type="coo_matrix"
    )
    return d.row, d.col, d.data


def assign(n, m, i, j, gain):
    # Unique private stop per row. Positive cost offset avoids sparse zero edges.
    k = gain > 0
    r = np.arange(n)
    c = max(0.0, gain.max(initial=0)) + 1
    costs = csr_matrix(
        (c - np.r_[gain[k], np.zeros(n)], (np.r_[i[k], r], np.r_[j[k], m + r])),
        shape=(n, m + n),
    )
    if not n:
        return r
    q = min_weight_full_bipartite_matching(costs)[1]
    return np.where(q < m, q, -1)


def match(a, b, r):
    i, j, d = edges(a, b[:, 1:], r)
    q = assign(len(a), len(b), i, j, len(a) + 1 - d / r)
    ids = np.full(len(a), -1, int)
    k = q >= 0
    ids[k] = b[q[k], 0]
    return ids, np.array(
        [
            k.sum(),
            len(a),
            len(b),
            np.linalg.norm(a[k, :2] - b[q[k], 1:], axis=1).sum() * 1000,
        ]
    )


def filter_peaks(peaks, h):
    return [a[(a[:, 2] >= h)].copy() for a in peaks]


def tune(peaks, truth, r):
    rows = []
    for h in np.arange(1.0, 4.51, 0.25):
        tp, n, m, err = np.sum(
            [match(a, b, r)[1] for a, b in zip(filter_peaks(peaks, h), truth)], 0
        )
        rows.append([h, 2 * tp / (n + m), tp / n if n else 0, tp / m, err / max(tp, 1)])
    return max(rows, key=lambda a: a[1])[0], rows


def prepare(root, k):
    demo = root / "test_data" / ("net_002" if k == 1 else "net_001")
    x, t, g, r = load(demo)
    grid = []
    for s in [0.25, 0.5, 0.75, 1, 1.5]:
        a = list(detect(x, g, r, s))
        _, rows = tune(a, t, r)
        grid.extend([[s] + row for row in rows])
    s, h, *_ = max(grid, key=lambda v: v[2])
    dev = filter_peaks(list(detect(x, g, r, s)), h)
    x2, t2, g2, r2 = load(root / "challenge_data" / f"simu{k}")
    assert len(x) == 20 and len(x2) == 500 and r == r2
    peaks = filter_peaks(list(detect(x2, g2, r, s)), h)
    return dict(grid=grid, scale=s, threshold=h, r=r), (dev, t), (peaks, t2)


def observations(peaks, truth, r, oracle):
    if oracle:
        # IDs, file order, amplitudes and supplied velocities never enter inference.
        sort = [np.lexsort((a[:, 2], a[:, 1])) for a in truth]
        a = [
            np.column_stack([p[o, 1:], np.ones((len(p), 2))])
            for p, o in zip(truth, sort)
        ]
        return a, [p[o, 0].astype(int) for p, o in zip(truth, sort)], None
    loc = [match(a, b, r) for a, b in zip(peaks, truth)]
    return peaks, [p for p, _ in loc], np.sum([x for _, x in loc], axis=0).tolist()


def compile_sparse(folder):
    file = Path(folder) / "sparse.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(file),
        ],
        check=True,
    )
    lib = ct.CDLL(str(file))
    I = ct.c_int
    A, D, F = [
        np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
        for t in (np.int32, float, np.float32)
    ]
    lib.features.argtypes = [I, I, A, A, D, F]
    lib.draw.argtypes = [I, I, A, A, D, D, D, I, I, I, D]
    lib.features.restype = lib.draw.restype = None
    return lib


def frozen():
    model = Joint()
    model.load_state_dict(
        {
            k: torch.tensor(w)
            for k, w in json.loads((OUT / "budget_control.json").read_text())[
                "weights"
            ].items()
        }
    )
    return model.eval()


def graph(n, m, i, j, s, lib):
    # Add stops, preserving the original edge indices through the inverse sort.
    order = np.lexsort((np.r_[j, np.full(n, m)], np.r_[i, np.arange(n)]))
    ptr = np.r_[0, np.cumsum(1 + np.bincount(i, minlength=n))].astype("i")
    dest = np.r_[j, np.full(n, m)][order].astype("i")
    base = np.r_[s, np.zeros(n)][order]
    x = np.empty((2, len(order), 7), "f")
    lib.features(n, m, ptr, dest, base, x)
    return ptr, dest, base, x, np.argsort(order)[: len(i)]


def belief(i, j, w):
    b = np.ones(len(w))
    for _ in range(50):
        wb = w * b
        a = w / (1 + np.maximum(0, np.bincount(i, wb)[i] - wb))
        b = 1 / (1 + np.maximum(0, np.bincount(j, a)[j] - a))
    wb = w * b
    return wb / (1 + np.bincount(i, wb)[i])


@torch.no_grad()
def transfer(n, m, i, j, s, model, lib, seed, draws=64, sweeps=4):
    ptr, dest, base, x, keep = graph(n, m, i, j, s, lib)
    init, kernel = [
        base + model(torch.from_numpy(a))[:, task].numpy() + 5 * a[:, 1]
        for task, a in enumerate(x)
    ]
    out = np.zeros((3, len(base)))
    lib.draw(n, m, ptr, dest, base, init, kernel, seed, draws, sweeps, out)
    raw, row, col = out[:, keep] / draws
    rb = 0.5 * (row + col)
    w = np.exp(s)

    def summary(k):
        u = 1 + np.bincount(k, w)[k]
        return np.stack(
            [1 / u, 1 - (1 + np.bincount(k, w * w)[k]) / u**2, np.log(u) / 10], 1
        )

    pairs = np.column_stack(
        [summary(i), summary(j), np.ones(len(i)) / 48, np.ones(len(i))]
    )
    a, b = coefficients(model.cv, torch.Tensor(pairs), False).numpy().T
    cv = raw + a * (rb - raw) + b * (row - raw)
    return dict(BP=belief(i, j, w), Raw=raw, RB=rb, Control=cv)


def history(frames, r, gate):
    # Steady gain constant-velocity (alpha-beta) filter. A miss resets history.
    vel = np.zeros_like(frames[0][:, :2])
    for a, b in zip(frames, frames[1:]):
        pred = a[:, :2] + vel
        i, j, d = edges(pred, b, gate)
        q = assign(len(a), len(b), i, j, gate - d)
        k = q >= 0
        nextvel = np.zeros_like(b[:, :2])
        nextvel[q[k]] = vel[k] + 0.6 * (b[q[k], :2] - pred[k])
        yield q
        vel = nextvel


def features(frames, k, r):
    a, b = frames[k : k + 2]
    i, j, d = edges(a, b, 1.0)
    u = a[i, :2]
    v = b[j, :2]
    # Offline constant-velocity support on either side of the proposed link.
    resid = []
    for t, p in [(k - 1, 2 * u - v), (k + 2, 2 * v - u)]:
        distance = (
            cKDTree(frames[t][:, :2]).query(p)[0]
            if 0 <= t < len(frames)
            else np.full(len(i), r)
        )
        resid.append(np.log1p(np.minimum(5, distance / r)))
    lo, hi = np.sort(resid, axis=0)
    x = np.column_stack(
        [
            np.ones(len(i)),
            np.log1p(d / r),
            d,
            lo,
            hi,
            abs(a[i, 3] - b[j, 3]) * 5,
            np.minimum(a[i, 2], b[j, 2]) / 2,
        ]
    )
    return i, j, d, x


def fit_edges(examples, r):
    # Symmetric conditional pseudolikelihood of a partial permutation with stop.
    data = []
    for frames, ids in examples:
        for k in range(len(frames) - 1):
            i, j, d, x = features(frames, k, r)
            y = (ids[k][i] >= 0) & (ids[k][i] == ids[k + 1][j])
            for a, b in [(i, j), (j, i)]:
                mask = y | ~np.isin(b, b[y])
                data.append((x[mask], y[mask], a[mask]))

    def loss(beta):
        val = 0.5 * beta @ beta
        grad = beta.copy()
        for x, y, a in data:
            z = x @ beta
            w = np.exp(z)
            den = 1 + np.bincount(a, w)
            val += np.log(den).sum() - z[y].sum()
            grad += x.T @ (w / den[a] - y)
        return val, grad

    fit = minimize(
        loss,
        np.zeros(7),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-12, 12)] + [(-12, 0)] * 5 + [(0, 12)],
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def links(a, b):
    keys, ia, ib = np.intersect1d(a, b, return_indices=True)
    return ia[keys >= 0], ib[keys >= 0]


def counts(a, b, u, v, q):
    # Only score after inference and only pairs of true-positive localizations.
    ia, ib = links(u, v)
    pred = np.flatnonzero((q >= 0) & (u >= 0))
    pred = pred[v[q[pred]] >= 0]
    good = u[pred] == v[q[pred]]
    dist = np.linalg.norm(a[pred, :2] - b[q[pred], :2], axis=1)
    all_d = np.linalg.norm(a[ia, :2] - b[ib, :2], axis=1)
    return np.array(
        [good.sum(), len(pred), len(ia), dist[good].sum(), dist.sum(), all_d.sum()]
    )


def metrics(c):
    tp, p, t, dt, dp, dg = c[:6]
    return dict(
        tp=int(tp),
        pred=int(p),
        truth=int(t),
        precision=tp / max(1, p),
        recall=tp / max(1, t),
        f1=2 * tp / max(1, p + t),
        Jmap=2 * dt / max(1.0e-12, dp + dg - dt) - 1,
    )


def train(dev, r, oracle):
    frames, ids, _ = observations(*dev, r, oracle)
    # Half-rate interleaved demos have the challenge's 20 ms interframe interval.
    examples = [(frames[k::2], ids[k::2]) for k in (0, 1)]
    gates = {}
    for gate in [0.15, 0.25, 0.4, 0.6, 0.8, 1.0]:
        c = sum(
            counts(a, b, u, v, q)
            for f, l in examples
            for a, b, u, v, q in zip(f, f[1:], l, l[1:], history(f, r, gate))
        )
        gates[gate] = metrics(c)["f1"]
    return max(gates, key=gates.get), fit_edges(examples, r), gates


def trajectory_counts(paths, ids, lag=8):
    total = ok = found = pure = 0
    for k in range(len(paths) + 1 - lag):
        s, e = links(ids[k], ids[k + lag])
        a = s.copy()
        clean = np.ones(len(s), bool)
        for l in range(k, k + lag):
            valid = a >= 0
            a[valid] = paths[l][a[valid]]
            valid = a >= 0
            clean &= valid
            clean[valid] &= ids[l + 1][a[valid]] == ids[k][s[valid]]
        ok += int((a == e).sum())
        found += int((a >= 0).sum())
        pure += int(clean.sum())
        total += len(s)
    return dict(
        eligible=total,
        retained=found,
        correct=ok,
        clean=pure,
        endpoint_recall=ok / max(1, total),
        clean_recall=pure / max(1, total),
    )


def evaluate(config, dev, test, oracle, model, lib):
    r = config["r"]
    gate, beta, gates = train(dev, r, oracle)
    frames, ids, loc = observations(*test, r, oracle)
    result = dict(
        gate=gate, gate_scores=gates, beta=beta.tolist(), localization=loc, methods={}
    )
    hist = history(frames, r, gate)
    tracks = {}
    scores = {}
    for k, (a, b) in enumerate(zip(frames, frames[1:])):
        i, j, d, x = features(frames, k, r)
        n, m = len(a), len(b)
        s = np.clip(x @ beta, -10, 10)
        prob = transfer(n, m, i, j, s, model, lib, 80000 + k)
        hard = dict(
            Distance=assign(n, m, i, j, gate - d),
            Velocity=next(hist),
            MAP=assign(n, m, i, j, s),
        )
        for name, p in prob.items():
            hard[name] = assign(n, m, i, j, 2 * np.clip(p, 0, 1) - 1)
        u, v = ids[k : k + 2]
        valid = (u[i] >= 0) & (v[j] >= 0)
        y = valid & (u[i] == v[j])
        for name, q in hard.items():
            tracks.setdefault(name, []).append(q)
            c = counts(a, b, u, v, q)
            p = prob.get(name, (q[i] == j).astype(float))
            # Sum squared edge error per true link. Include ungated positives.
            loss = np.sum((p[valid] - y[valid]) ** 2) + c[2] - y.sum()
            scores.setdefault(name, []).append(
                np.r_[c, loss, np.sum((p < 0) | (p > 1)), len(p), y.sum()]
            )

    def report(c):
        return dict(
            **metrics(c),
            squared_error=c[6] / max(1, c[2]),
            outside=int(c[7]),
            edges=int(c[8]),
            gated_true=int(c[9]),
            mm=c[3:6].tolist(),
        )

    for name, rows in scores.items():
        result["methods"][name] = dict(
            **report(np.sum(rows, 0)),
            lag8=trajectory_counts(tracks[name], ids),
            blocks=[report(np.sum(b, 0)) for b in np.array_split(rows, 10)],
        )
    return result


def run(root):
    torch.set_num_threads(1)
    model = frozen()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_sparse(tmp)
        fn = compile_control(tmp)
        for k in (1, 2):
            config, dev, test = prepare(root, k)
            result[f"simu{k}"] = dict(detector=config)
            for key in ["AVI", "Oracle"]:
                report = evaluate(config, dev, test, key == "Oracle", model, lib)
                result[f"simu{k}"][key] = report
                print(
                    k,
                    key,
                    [
                        (n, round(a["f1"], 4), round(a["Jmap"], 4))
                        for n, a in report["methods"].items()
                    ],
                    flush=True,
                )
            result[f"simu{k}"]["offline"] = diagnostic(config, test)
            result[f"simu{k}"]["long"] = long_test(config, dev, test, model, fn, k)
    return result


@torch.no_grad()
def path_readout(fn, z, u, pairs, model, seed):
    rng = np.random.default_rng(seed)
    d, h = context(z, u)
    initial = d[1] + predict(model, d[2], 0).numpy()
    kernel = d[1] + predict(model, h, 1).numpy()
    n = len(z)
    _, x = long_pairs(z, u)
    ab = coefficients(model.cv, x, False).numpy()
    s, _ = transport(d, initial, np.full((DRAWS * REPEATS, n), n), n, rng, False)
    for _ in range(4):
        s, _ = transport(d, kernel, s, 8, rng)
    for batch in np.split(s, REPEATS):
        v = terms(fn, z, batch, u)[:, pairs[0], pairs[1]]
        yield v[0], v[0] + (ab * v[1:].T).sum(1)


def long_test(config, dev, test, model, fn, k):
    """Exploratory test in the native 48-frame, lag >=8 regime."""
    r = config["r"]
    _, beta, _ = train(dev, r, False)
    frames, ids, _ = observations(*test, r, False)
    # Fix windows geometrically, selecting by detection count only.
    width = 5.0 if k == 1 else 0.8
    rows = []
    for start in range(0, 500, 50):
        seg = frames[start : start + 48]
        t = np.repeat(np.arange(48), list(map(len, seg)))
        cells = np.floor(np.vstack(seg)[:, :2] / width).astype(int)
        cell, idx, count = np.unique(
            cells, axis=0, return_counts=True, return_inverse=True
        )
        idx = idx.ravel()
        offsets = np.r_[0, np.cumsum(list(map(len, seg)))]
        # Compute evidence on full frames before restricting to a tile.
        edgeset = []
        for l in range(47):
            i, j, d, x = features(seg, l, r)
            edgeset.append(
                (offsets[l] + i, offsets[l + 1] + j, np.clip(x @ beta, -10, 10))
            )
            if l < 46:
                # One missed frame allowed, with fixed weaker position-only odds.
                i, j, d = edges(seg[l], seg[l + 2], 2.0)
                edgeset.append((offsets[l] + i, offsets[l + 2] + j, -1.0 - d / (2 * r)))
        for tile in np.argsort(-count, kind="stable")[:2]:
            keep = idx == tile
            n = int(keep.sum())
            u = t[keep]
            z = np.full((n, n + 1), -np.inf)
            z[:, -1] = 0
            ix = np.cumsum(keep) - 1
            for i, j, s in edgeset:
                valid = keep[i] & keep[j]
                z[ix[i[valid]], ix[j[valid]]] = s[valid]
            pairs = np.where(u[None, :] - u[:, None] >= 8)
            approx = bp(z)[pairs]
            samples = list(
                path_readout(
                    fn, z, u, pairs, model, 800000 * k + start * 1000 + int(tile)
                )
            )
            truth = np.concatenate(ids[start : start + 48])[keep]
            a, b = truth[pairs[0]], truth[pairs[1]]
            good = (a >= 0) & (b >= 0)
            y = (a == b) & good
            row = dict(
                start=start,
                cell=cell[tile].tolist(),
                nodes=n,
                positives=int(y.sum()),
                pairs=int(good.sum()),
                draws=DRAWS,
                repeats=REPEATS,
            )
            # Structural upper bound, ignoring conflicts and the posterior odds.
            reach = np.isfinite(z[:, :n])
            for v in range(n - 1, -1, -1):
                for w in np.flatnonzero(reach[v]):
                    reach[v] |= reach[w]
            # Exploratory sensitivity, no selection on the evaluation data.
            row["continuation"] = {}
            for shift in (-2, 0, 2, 4, 6):
                zz = z.copy()
                zz[:, :-1] += shift
                pred = bp(zz)[pairs]
                row["continuation"][str(shift)] = dict(
                    sse=float(np.sum((pred[good] - y[good]) ** 2)),
                    mass=float(pred[y].sum()),
                )
            row["reachable"] = int(np.sum(reach[pairs] & y))
            at8 = good & (u[pairs[1]] - u[pairs[0]] == 8)
            row["true8"] = int(np.sum(at8 & y))
            row["reachable8"] = int(np.sum(reach[pairs] & at8 & y))
            for name, P in [
                ("BP", approx[None, :]),
                ("Paired", np.stack([v[0] for v in samples])),
                ("Control", np.stack([v[1] for v in samples])),
            ]:
                err8 = float(np.sum((P[:, at8] - y[at8]) ** 2, axis=1).mean())
                P = P[:, good]
                row[name] = dict(
                    sse8=err8,
                    sse=float(np.mean(np.sum((P - y[good]) ** 2, axis=1))),
                    variance=float(np.var(P, axis=0).sum()),
                    mass=float(P[:, y[good]].sum(1).mean()),
                    outside=int(((P < 0) | (P > 1)).sum()),
                )
            # Same seeds and network, with a different continuation prior.
            zz = z.copy()
            zz[:, :-1] += 6
            shifted = list(
                path_readout(
                    fn, zz, u, pairs, model, 800000 * k + start * 1000 + int(tile)
                )
            )
            for index, tag in enumerate(["ShiftRaw", "ShiftControl"]):
                pred = np.stack([v[index] for v in shifted])[:, good]
                row[tag] = dict(
                    sse=float(np.sum((pred - y[good]) ** 2, axis=1).mean()),
                    mass=float(pred[:, y[good]].sum(1).mean()),
                    variance=float(np.var(pred, axis=0).sum()),
                )
            rows.append(row)
    return rows


def offline(frames, k, r):
    # Post-hoc diagnostic. Two straight-line support points on each side.
    a, b = frames[k : k + 2]
    i, j, d = edges(a, b, 1.6)
    u, v = a[i, :2], b[j, :2]
    s = 1.5 - 1.6 * np.log1p(d / (2 * r)) - 5 * abs(a[i, 3] - b[j, 3])
    for t in [-2, -1, 2, 3]:
        if 0 <= k + t < len(frames):
            delta = cKDTree(frames[k + t][:, :2]).query(u + t * (v - u))[0]
            sigma = r * (1.3 if t in (-1, 2) else 2.0)
            s += 1.3 * np.exp(-0.5 * (delta / sigma) ** 2) - 0.35
    return assign(len(a), len(b), i, j, s)


def diagnostic(config, test):
    frames, ids, _ = observations(*test, config["r"], False)
    paths = [offline(frames, k, config["r"]) for k in range(len(frames) - 1)]
    c = [
        counts(a, b, u, v, q)
        for a, b, u, v, q in zip(frames, frames[1:], ids, ids[1:], paths)
    ]
    return dict(
        **metrics(sum(c)),
        lag8=trajectory_counts(paths, ids),
        blocks=[metrics(sum(b)) for b in np.array_split(c, 10)],
    )


def figure(data):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ["#006B73", "#B34718"]
    names = ["Velocity", "MAP", "BP", "Raw", "RB", "Control", "offline"]
    labels = [
        "Velocity",
        "MAP",
        "BP",
        "Transport",
        "Fixed RB",
        "Learned CV",
        "Six frames*",
    ]
    fig, axs = plt.subplots(
        1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1.06, 1, 1.3]}
    )
    for k, c in enumerate(colors):
        r = data[f"simu{k+1}"]
        methods = dict(r["AVI"]["methods"], offline=r["offline"])
        for a, key in zip(axs[:2], ["f1", "Jmap"]):
            vals = [methods[n][key] for n in names]
            a.scatter(
                vals, np.arange(len(vals)) + 0.24 * (k - 0.5), s=42, color=c, zorder=3
            )
        rows = r["long"]
        denom = sum(w["positives"] for w in rows)
        xx = [-2, 0, 2, 4, 6]
        yy = [sum(w["continuation"][str(b)]["sse"] for w in rows) / denom for b in xx]
        axs[2].plot(xx, yy, "o-", color=c, linewidth=2, markersize=5)
        axs[2].scatter(
            [0, 6],
            [
                sum(w[n]["sse"] for w in rows) / denom
                for n in ("Control", "ShiftControl")
            ],
            marker="D",
            s=82,
            facecolors="none",
            edgecolors=c,
            zorder=4,
            linewidths=1.6,
        )
    for i, a in enumerate(axs):
        a.spines[["top", "left", "right"]].set_visible(False)
        a.spines["bottom"].set_color("#AAAAAA")
        a.tick_params(length=0, pad=6, labelsize=10)
        a.set_axisbelow(True)
        a.grid(axis="y" if i == 2 else "x", color="#DFE5E8")
        a.set_title(
            ["Link F1", "Distance score", "Identity error at lag ≥ 8"][i],
            loc="left",
            fontweight="bold",
            pad=10,
        )
        if i < 2:
            a.set_yticks(range(7), labels if i == 0 else [""] * 7)
            a.set_ylim(6.6, -0.6)
            a.axhline(5.5, color="#AAAAAA", ls="--", lw=0.8)
        else:
            a.set_xticks(xx)
            a.set_xlabel("Added log weight per link", labelpad=7)
            a.set_ylim(0.28, 1.08)
            a.axhline(1, ls="--", lw=1, color="#72818A")
    axs[0].set_xlim(0.5, 1.01)
    axs[1].set_xlim(-0.72, 0.72)
    axs[1].axvline(0, color="#72818A", lw=1)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=c, label=n)
            for c, n in zip(colors, ["2.84 MHz", "7.24 MHz"])
        ]
        + [
            Line2D([], [], color="#444", label="BP path products"),
            Line2D(
                [],
                [],
                ls="",
                marker="D",
                markerfacecolor="none",
                color="#444",
                label="Learned controls",
            ),
        ],
        loc="upper center",
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.76, wspace=0.22)
    fig.text(
        0.104,
        0.04,
        "* Exploratory six-frame tracker. Both link metrics use the full movies.",
        fontsize=9,
        color="#364550",
    )
    fig.savefig(OUT / "ultra_sr.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(data):
    (OUT / "ultra_sr.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    figure(data)


if __name__ == "__main__":
    save(run(Path(sys.argv[1])))
