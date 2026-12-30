"""Global path-cover revision with trajectory and local flow consistency."""

from types import SimpleNamespace
import json
import numpy as np
import torch
from scipy.spatial import cKDTree
from . import long_returns as lr, magnitude_cover as mc
from .bridge_transfer import OUT


def build(frames, r, fit, prior):
    off, i, j, h, x, nodes = G = lr.graph(frames, r)
    with torch.no_grad():
        score = fit[0](G)[0].numpy().astype(float)
    i, j, h = i.numpy(), j.numpy(), h.numpy()
    # Guarantee that all earlier physical decisions can be retained.
    z = lr.gaps(frames, off, prior["gate"], r)
    physical = lr.stitch(*z, (np.asarray(prior["stitch_weights"]), prior["stitch_cut"]))
    time = np.repeat(np.arange(len(frames)), np.diff(off))
    n = len(physical)
    a = np.flatnonzero(physical >= 0)
    missing = ~np.isin(a * n + physical[a], i * n + j)
    a = a[missing]
    pos = np.vstack(frames)[:, :2] / r
    return dict(
        i=np.r_[i, a],
        j=np.r_[j, physical[a]],
        time=time,
        off=off,
        pos=pos,
        physical=physical,
        score=np.r_[score, np.full(len(a), -30.0)],
        size=len(i),
    )


def assignment(g, solver, s):
    e = solver.pick(s)
    q = np.full(len(g["time"]), -1)
    q[g["i"][e]] = g["j"][e]
    return q


def velocity(g, q):
    t, x = g["time"], g["pos"]
    a = np.flatnonzero(q >= 0)
    b = q[a]
    v = (x[b] - x[a]) / (t[b] - t[a])[:, None]
    incoming = np.full_like(x, np.nan)
    outgoing = incoming.copy()
    incoming[b] = v
    outgoing[a] = v
    return a, b, incoming, outgoing


def local_field(g, q):
    # Neighbourhood medians on the reference solution, using only links
    # whose two endpoints are temporally separated from the query.
    a, b, _, v = velocity(g, q)
    x, t = g["pos"], g["time"]
    tree = cKDTree((x[a] + x[b]) / 2)
    out = np.zeros_like(x)
    scale = np.ones(len(x))
    for ind in np.array_split(np.arange(len(x)), max(1, len(x) // 5000)):
        dist, k = tree.query(x[ind], k=min(48, len(a)))
        valid = (abs(t[a[k]] - t[ind, None]) > 1) & (abs(t[b[k]] - t[ind, None]) > 1)
        use = valid & (np.cumsum(valid, 1) <= 12)
        support = use.sum(1) >= 3
        u = np.where(use[support, :, None], v[a[k[support]]], np.nan)
        median = np.nanmedian(u, axis=1)
        out[ind[support]] = median
        scale[ind[support]] = (
            0.25
            + np.nanmedian(np.linalg.norm(u - median[:, None, :], axis=-1), axis=1)
            + 0.04 * np.min(dist[support], axis=1)
        )
        scale[ind[~support]] = 1e4
    return out, scale


def cues(g, q):
    x, t, i, j = g["pos"], g["time"], g["i"], g["j"]
    h = t[j] - t[i]
    dv = (x[j] - x[i]) / h[:, None]
    _, _, back, front = velocity(g, q)
    flow, spread = local_field(g, q)

    def bonus(pred, scale):
        d = ((dv - pred) ** 2).sum(1)
        return np.nan_to_num(1 - np.log1p(d / scale**2), nan=0.0).clip(-3, 1)

    smooth = 0.5 * (bonus(back[i], 0.5) + bonus(front[j], 0.5))
    field = 0.5 * (bonus(flow[i], spread[i]) + bonus(flow[j], spread[j]))
    return smooth, field


def metrics(g, q, ids, truth):
    t = g["time"]
    label = np.concatenate(ids)
    cur = np.arange(len(q))
    result = {}
    clean = label >= 0
    for lag in range(1, 65):
        ix = np.flatnonzero((cur >= 0) & (t[cur] < t + lag))
        cur[ix] = q[cur[ix]]
        clean[ix] &= label[ix] == label[cur[ix]]
        if lag not in (1, 4, 8, 16, 32, 64) or lag >= len(ids):
            continue
        ix = np.flatnonzero((cur >= 0) & (t[cur] == t + lag))
        ok = (label[ix] >= 0) & (label[ix] == label[cur[ix]])
        n = sum(
            len(lr.u.links(a[:, 0], b[:, 0])[0]) for a, b in zip(truth, truth[lag:])
        )
        result[str(lag)] = [int(ok.sum()), len(ix), n, int(clean[ix].sum())]
    a = np.flatnonzero((g["physical"] >= 0) & (t[g["physical"]] == t + 1))
    result["adjacent"] = [int((q[a] != g["physical"][a]).sum()), len(a)]
    return result


def combine(rows):
    out = {}
    for key in rows[0]:
        counts = np.sum([r[key] for r in rows], 0)
        if key == "adjacent":
            out[key] = counts.tolist()
        else:
            tp, p, n, clean = counts
            out[key] = dict(
                f1=2 * tp / (p + n), clean=2 * clean / (p + n), counts=counts.tolist()
            )
    return out


def setup(g, fn):
    s = mc.Fast(SimpleNamespace(i=g["i"], j=g["j"]), fn)
    score = g["score"].copy()
    q = assignment(g, s, score)
    smooth, local = cues(g, q)
    keep = g["physical"][g["i"]] == g["j"]
    # Preserve an explicit physical alternative, including a small number
    # of edges outside the four-neighbour neural shortlist.
    base = score.clip(-6, 8)
    return s, q, (base, keep, smooth, local)


def solve(g, solver, features, params):
    s, keep, smooth, local = features
    bias, anchor, accel, flow = params
    return assignment(
        g, solver, s + bias + anchor * keep + accel * smooth + flow * local
    )


def select(demo, fn):
    from itertools import product

    data = []
    for g, ids, truth in demo:
        solver, _, features = setup(g, fn)
        data.append((g, ids, truth, solver, features))
    trials = []
    for p in product(
        (-1.0, 0.0, 1.0, 2.0), (0.0, 1.5, 4.0, 8.0), (0.0, 1.0, 3.0), (0.0, 1.0, 3.0)
    ):
        rows = [
            metrics(g, solve(g, solver, x, p), ids, gt)
            for g, ids, gt, solver, x in data
        ]
        res = combine(rows)
        score = 0.2 * res["1"]["f1"] + 0.5 * res["4"]["f1"] + 0.3 * res["8"]["f1"]
        trials.append((score, p))
    return max(trials, key=lambda z: z[0]), trials


def locked(g, solver, features, params):
    # Restrict the identical final optimization to the face that fixes all
    # previous adjacent links. All other admissible edges remain available.
    i, j, t = g["i"], g["j"], g["time"]
    prev = g["physical"]
    required = (prev >= 0) & (t[prev] == t + 1)
    occupied = np.zeros(len(prev), bool)
    occupied[prev[required]] = True
    s, keep, smooth, local = features
    bias, anchor, accel, flow = params
    value = s + bias + anchor * keep + accel * smooth + flow * local
    value[required[i] | occupied[j]] = -1
    value[required[i] & keep] = 1
    z = assignment(g, solver, value)
    if not np.array_equal(z[required], prev[required]):
        raise AssertionError("Changed locked link")
    return z


def benchmark(block, fn, best):
    from time import process_time_ns as now

    g, ids, gt = block
    solver = mc.Fast(SimpleNamespace(i=g["i"], j=g["j"]), fn)

    # Same pre-scored graph. Neither chosen demo setting uses local flow.
    # Avoid the optional nearest-neighbour pass when its coefficient is zero.
    def infer(name):
        begin = now()
        q = assignment(g, solver, g["score"])
        if name == "links":
            return q, (now() - begin) / 1e6
        i, j, x, t = g["i"], g["j"], g["pos"], g["time"]
        smooth = local = 0.0
        if best[3] != 0:
            smooth, local = cues(g, q)
        elif best[2] != 0:
            _, _, back, front = velocity(g, q)
            v = (x[j] - x[i]) / (t[j] - t[i])[:, None]

            def adjust(z):
                return np.nan_to_num(
                    1 - np.log1p(((v - z) ** 2).sum(1) / 0.25), nan=0.0
                ).clip(-3, 1)

            smooth = 0.5 * (adjust(back[i]) + adjust(front[j]))
        x = (g["score"].clip(-6, 8), g["physical"][i] == j, smooth, local)
        solve_fn = locked if name == "locked" else solve
        z = solve_fn(g, solver, x, best)
        return z, (now() - begin) / 1e6

    timings = {k: [] for k in ("links", "locked", "selected")}
    answers = {}
    for run in range(3):
        for name in np.roll(list(timings), run):
            q, ms = infer(name)
            if name in answers:
                np.testing.assert_array_equal(answers[name], q)
            answers[name] = q
            timings[name].append(ms)
    answers["physical"] = g["physical"]
    # How many frozen one-step decisions were right, before and after revision?
    t = g["time"]
    labels = np.concatenate(ids)
    old, new = answers["physical"], answers["selected"]
    ix = np.flatnonzero((old >= 0) & (t[old] == t + 1) & (old != new))

    def correct(z):
        return (
            (z[ix] >= 0)
            & (labels[ix] >= 0)
            & (labels[z[ix]] == labels[ix])
            & (t[z[ix]] == t[ix] + 1)
        )

    changed = np.bincount(2 * correct(old).astype(int) + correct(new), minlength=4)
    return dict(
        rows={name: metrics(g, q, ids, gt) for name, q in answers.items()},
        ms=timings,
        changed=changed.tolist(),
    )


def experiment(get, fn):
    best, trials = select([get(True, i) for i in (0, 1)], fn)
    blocks = [benchmark(get(False, i), fn, best[1]) for i in range(4)]
    summary = {
        name: combine([b["rows"][name] for b in blocks]) for name in blocks[0]["rows"]
    }
    return dict(demo=best, search=trials, blocks=blocks, summary=summary)


def run(root, k, fn, prepared=None):
    cfg, dev, test = lr.u.prepare(root, k) if prepared is None else prepared
    prior = json.loads((OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    r = cfg["r"]
    fit = lr.train(dev, r, False)

    def get(is_demo, idx):
        a, b = dev if is_demo else test
        sl = slice(idx, None, 2) if is_demo else slice(128 * idx, 128 * (idx + 1))
        g = build(a[sl], r, fit, prior)
        ids = lr.u.observations(a[sl], b[sl], r, False)[1]
        return g, ids, b[sl]

    return experiment(get, fn)


def longer(prepared, k, best, fn):
    """Same challenge frames in two 250-frame partitions. No refitting on IDs."""
    cfg, dev, (a, b) = prepared
    prior = json.loads((OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    r = cfg["r"]
    fit = lr.train(dev, r, False)
    blocks = []
    for start in (0, 250):
        sl = slice(start, start + 250)
        g = build(a[sl], r, fit, prior)
        solver, base, x = setup(g, fn)
        pred = dict(
            physical=g["physical"],
            links=base,
            selected=solve(g, solver, x, best),
            locked=locked(g, solver, x, best),
            no_anchor=solve(g, solver, x, (best[0], 0.0, best[2], best[3])),
            no_velocity=solve(g, solver, x, (best[0], best[1], 0.0, 0.0)),
        )
        ids = lr.u.observations(a[sl], b[sl], r, False)[1]
        blocks.append({key: metrics(g, q, ids, b[sl]) for key, q in pred.items()})
        del g, solver, base, x, pred
    return dict(
        blocks=blocks,
        summary={name: combine([row[name] for row in blocks]) for name in blocks[0]},
    )
