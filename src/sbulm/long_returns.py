"""Neural path covers with missed observations and uncertain termination."""

from scipy.special import expit, logit
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from . import ultra_sr as u
from .visibility import first_event

H = 4
LAGS = (1, 4, 8, 16, 32, 64)


def graph(frames, r):
    trees = [cKDTree(a[:, :2]) for a in frames]
    offset = np.r_[0, np.cumsum([len(a) for a in frames])]
    data = []
    for t, a in enumerate(frames):
        for lag in range(1, min(len(frames) - t, H + 1)):
            b = frames[t + lag]
            d, j = trees[t + lag].query(a[:, :2], k=4, distance_upper_bound=1.5 * lag)
            i, p = np.where(np.isfinite(d))
            j = j[i, p]
            x = a[i, :2]
            y = b[j, :2]
            v = (y - x) / lag
            speed = np.linalg.norm(v, axis=1)

            def nearest(k, z):
                d = trees[k].query(z)[0] if 0 <= k < len(frames) else np.full(len(i), r)
                return np.log1p(np.minimum(d / r, 5))

            left = nearest(t - 1, x - v)
            right = nearest(t + lag + 1, y + v)
            inside = np.zeros(len(i))
            for s in range(1, lag):
                inside += nearest(t + s, x + s * v)
            f = np.column_stack(
                [
                    np.log1p(speed / r),
                    speed,
                    np.minimum(left, right),
                    np.maximum(left, right),
                    inside / max(lag - 1, 1),
                    5 * abs(a[i, 3] - b[j, 3]),
                    np.minimum(a[i, 2], b[j, 2]) / 2,
                    np.minimum(a[i, 3], b[j, 3]) * 2,
                    np.tile([lag / 4, lag == 1, lag == 2, lag == 3], (len(i), 1)),
                ]
            )
            data.append(
                (
                    i + offset[t],
                    j + offset[t + lag],
                    np.full(len(i), lag),
                    f.astype("f"),
                )
            )
    i, j, g, X = map(np.concatenate, zip(*data))
    near = []
    for src in (i, j):
        s = np.full(offset[-1], 2.0)
        k = g == 1
        np.minimum.at(s, src[k], X[k, 0])
        near.append(s)
    p = np.concatenate(frames)
    nodes = np.column_stack([p[:, 2] / 3, p[:, 3], *near])
    return (
        offset,
        torch.tensor(i),
        torch.tensor(j),
        torch.tensor(g),
        torch.from_numpy(X),
        torch.Tensor(nodes),
    )


def targets(graph, ids, truth):
    off, i, j, lag, *_ = graph
    n = off[-1]
    dest = np.full(n, -1)
    life = np.zeros(n, int)
    for t in range(len(ids) - 1):
        h = min(H, len(ids) - 1 - t)
        g, k, alive, _ = first_event(ids, truth, t, h)
        ok = g > 0
        dest[off[t] + np.flatnonzero(ok)] = off[t + g[ok]] + k[ok]
        life[off[t] : off[t + 1]] = alive.cumprod(0).sum(0)
    hit = dest[i.numpy()] == j.numpy()
    return torch.tensor(hit), torch.tensor(life), torch.tensor(np.concatenate(ids) >= 0)


class Cover(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(12, 20), nn.SiLU(), nn.Linear(20, 1))
        self.events = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, H + 2))

    def forward(self, G):
        off, i, j, g, x, nodes = G
        a = self.events(nodes)
        birth = a[:, 0]
        termination = a[:, 1:]
        score = torch.cat([self.pair(z).flatten() for z in x.split(65536)])
        return score - termination.logsumexp(1)[i] - birth[j], termination


def objective(model, G, Y, joint):
    off, i, j, lag, x, nodes = G
    hit, life, alive = Y
    s, end = model(G)
    n = len(nodes)
    # Conditional row/column log likelihood given the other labelled links.
    val = 0.0
    for a, b in [(i, j), (j, i)]:
        taken = torch.zeros(n, dtype=torch.bool)
        taken[b[hit]] = True
        w = s.exp() * (hit | ~taken[b])
        val += torch.zeros(n).scatter_add(0, a, w).log1p().mean() - s[hit].sum() / n
    # A terminal peak can stay alive but undetected for 0,...,4 frames.
    linked = torch.zeros(n, dtype=torch.bool)
    linked[i[hit]] = True
    null = alive & ~linked & (torch.arange(n) < off[-1 - H])
    if joint and null.any():
        val = (
            val
            + nn.functional.cross_entropy(end[null], life[null], reduction="sum") / n
        )
    return val


def train(dev, r, joint=True):
    peaks, ids, _ = u.observations(*dev, r, False)
    data = []
    hist = np.full(H + 1, 0.5)
    for t in (0, 1):
        G = graph(peaks[t::2], r)
        Y = targets(G, ids[t::2], dev[1][t::2])
        data.append((G, Y))
        hit, life, valid = Y
        valid = valid.clone()
        valid[G[1][hit]] = False
        valid[G[0][-1 - H] :] = False
        hist += np.bincount(life[valid], minlength=H + 1)
    torch.manual_seed(9611)
    model = Cover()
    opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.05)
    for _ in range(145):
        opt.zero_grad()
        loss = sum(objective(model, G, Y, joint) for G, Y in data)
        loss.backward()
        opt.step()
    return model.eval(), hist / hist.sum()


def beliefs(i, j, score, n, steps=30):
    # Positive partial-matching weights. The extra null option has weight one.
    w = np.exp(np.clip(score.astype(float), -18, 18))
    b = np.ones(len(i))
    for _ in range(steps):
        wb = w * b
        a = w / (1 + np.maximum(0, np.bincount(i, wb, minlength=n)[i] - wb))
        b = 1 / (1 + np.maximum(0, np.bincount(j, a, minlength=n)[j] - a))
    edge = w * b
    norm = 1 + np.bincount(i, edge, minlength=n)
    return edge / norm[i], 1 / norm


@torch.no_grad()
def infer(G, fit, mode):
    off, i, j, g, _, _ = G
    model, prior = fit
    score, terminal = model(G)
    i, j, g, s = [v.numpy() for v in (i, j, g, score)]
    n = off[-1]
    state = (
        terminal.softmax(1).numpy()
        if mode == "joint"
        else np.broadcast_to(prior, (n, H + 1))
    )
    if mode == "adjacent":
        keep = g == 1
        i, j, g, s = i[keep], j[keep], g[keep], s[keep]
    # Positive edges only can enter a MAP solution, all edges enter BP.
    q = u.assign(n, n, i, j, s)
    edge, null = beliefs(i, j, s, n)
    hidden = np.column_stack(
        [
            np.bincount(i, edge * (g > h), minlength=n) + null * state[:, h:].sum(1)
            for h in range(1, H)
        ]
    )
    return q, hidden


def evaluate(off, q, hidden, ids, gt):
    labels = np.concatenate(ids)
    # Positive-length paths, with unmatched vertices allowed as singletons.
    incoming = np.zeros(len(q), bool)
    incoming[q[q >= 0]] = True
    birth = (~incoming) & (q >= 0)
    end = incoming & (q < 0)
    tracks = np.flatnonzero(birth)
    nlinks = 0
    while len(tracks):
        tracks = tracks[q[tracks] >= 0]
        nlinks += len(tracks)
        tracks = q[tracks]
    assert nlinks == (q >= 0).sum()
    frames = np.repeat(np.arange(len(ids)), np.diff(off))
    cur = np.arange(len(q))
    rows = []
    counts = np.zeros((len(LAGS), 4), int)
    clean = np.ones(len(q), bool)
    for h in range(1, max(LAGS) + 1):
        a = np.flatnonzero(cur >= 0)
        move = a[frames[cur[a]] < frames[a] + h]
        cur[move] = q[cur[move]]
        active = move[cur[move] >= 0]
        clean[active] &= (labels[active] >= 0) & (labels[cur[active]] == labels[active])
        if h not in LAGS:
            continue
        ix = np.flatnonzero(cur >= 0)
        ix = ix[frames[cur[ix]] == frames[ix] + h]
        tp = (labels[ix] >= 0) & (labels[cur[ix]] == labels[ix])
        eligible = sum(len(u.links(x, y)[0]) for x, y in zip(ids, ids[h:]))
        counts[LAGS.index(h)] = [tp.sum(), len(ix), eligible, clean[ix].sum()]
    for t in range(len(ids) - H):
        g, dest, alive, _ = first_event(ids, gt, t, H)
        a = np.flatnonzero(ids[t] >= 0)
        idx = a + off[t]
        pred = q[idx]
        valid = pred >= 0
        returned = g[a] >= 2
        good = returned & valid & (pred == off[t + g[a]] + dest[a])
        proposed = valid & (frames[pred.clip(0)] >= t + 2)
        # At step h, no intermediate detection yet and physically present.
        target = ((g[a, None] == 0) | (g[a, None] > np.arange(1, H))) & alive[
            : H - 1, a
        ].T
        p = hidden[idx]
        rows.append(
            np.r_[
                good.sum(),
                proposed.sum(),
                returned.sum(),
                ((target - p) ** 2).sum(),
                target.sum(),
                p.sum(),
                p.size,
            ]
        )
    return np.array([birth.sum(), end.sum(), nlinks]), counts, np.sum(rows, 0)


def reduce_rows(rows):
    tracks, counts, z = [np.sum(c, axis=0) for c in zip(*rows)]
    hit, pred, truth, err, y, p, n = z

    def link(a, b, c):
        return dict(
            correct=int(a),
            predicted=int(b),
            eligible=int(c),
            f1=2 * float(a) / max(1, int(b + c)),
            recall=float(a) / max(1, int(c)),
        )

    return dict(
        tracks=int(tracks[0]),
        ends=int(tracks[1]),
        edges=int(tracks[2]),
        gap=link(hit, pred, truth),
        brier=err / n,
        true_missed=y / n,
        pred_missed=p / n,
        identity={
            str(h): dict(**link(a, b, c), clean_recall=float(d) / max(1, int(c)))
            for h, (a, b, c, d) in zip(LAGS, counts)
        },
    )


def calibration(dev, r, fit):
    # Calibrate cumulative missed-event probabilities. Share an increasing
    # map over all three horizons so the predictions remain nested.
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    p, obs = [], []
    frames, ids, _ = u.observations(*dev, r, False)
    for phase in [0, 1]:
        G = graph(frames[phase::2], r)
        labels = ids[phase::2]
        probs = infer(G, fit, "joint")[1]
        for t in range(len(labels) - H):
            gap, _, inside, _ = first_event(labels, dev[1][phase::2], t, H)
            ix = np.flatnonzero(labels[t] >= 0)
            p.append(probs[G[0][t] + ix])
            obs.append(
                ((gap[ix, None] == 0) | (gap[ix, None] > np.arange(1, H)))
                & inside[: H - 1, ix].T
            )
    x = logit(np.vstack(p).clip(1e-5, 1 - 1e-5)).ravel()
    y = np.vstack(obs)

    def objective(w):
        s = w[0] + w[1] * x
        return (np.logaddexp(0, s) - y.ravel() * s).sum() + 0.5 * w @ w

    opt = minimize(objective, np.array([0.0, 1.0]), bounds=[(None, None), (0.0, None)])
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x, y.mean(0)


def history(frames, off, gate, r):
    q = np.full(off[-1], -1)
    for t, v in enumerate(u.history(frames, r, gate)):
        valid = v >= 0
        q[off[t] + np.where(valid)[0]] = off[t + 1] + v[valid]
    return q


def gaps(frames, off, gate, r, shift=0):
    # Freeze all one-step decisions. Only score pairs between a free tail and
    # a free head. Interior velocities come from the segments themselves.
    q = history(frames, off, gate, r)
    p = np.full(len(q), -1)
    p[q[q >= 0]] = np.where(q >= 0)[0]
    points = np.vstack(frames)
    x = points[:, :2]
    back = np.where(p[:, None] >= 0, x - x[p], 0.0)
    ahead = np.where(q[:, None] >= 0, x[q] - x, 0.0)
    parts = []
    for t in range(len(frames) - 2):
        a = np.arange(off[t], off[t + 1])
        a = a[q[a] < 0]
        for h in range(2, min(H + 1, len(frames) - t)):
            # Nonzero shifts supply temporal decoys for calibration only.
            dest = (t + h + shift) % len(frames)
            b = np.arange(off[dest], off[dest + 1])
            b = b[p[b] < 0]
            d, ix = cKDTree(x[b]).query(
                x[a] + h * back[a], k=4, distance_upper_bound=1.0 * h
            )
            ii, jj = np.where(np.isfinite(d))
            i = a[ii]
            j = b[ix[ii, jj]]
            v = (x[j] - x[i]) / h

            def norm(y):
                return np.log1p(np.linalg.norm(y, axis=1) / r)

            feat = np.column_stack(
                [
                    np.ones(len(i)),
                    np.full(len(i), h - 2),
                    norm(v),
                    norm(v - back[i]),
                    norm(v - ahead[j]),
                    norm(back[i] - ahead[j]),
                    p[i] >= 0,
                    q[j] >= 0,
                    np.minimum(points[i, 2], points[j, 2]),
                    abs(points[i, 3] - points[j, 3]) * 4,
                ]
            )
            parts.append((i, j, feat))
    return q, *map(np.concatenate, zip(*parts))


def stitch(q, i, j, x, fit):
    # Solve only on the represented endpoint indices.
    w, cut = fit
    a, ix = np.unique(i, return_inverse=True)
    b, jx = np.unique(j, return_inverse=True)
    z = u.assign(len(a), len(b), ix, jx, x @ w - cut)
    aug = q.copy()
    aug[a[z >= 0]] = b[z[z >= 0]]
    return aug


def train_stitch(dev, r, gate):
    from .ultra_bridge import classify

    peaks, ids, _ = u.observations(*dev, r, False)
    data = []
    for k in (0, 1):
        frames = peaks[k::2]
        off = np.r_[0, np.cumsum(list(map(len, frames)))]
        q, i, j, x = gaps(frames, off, gate, r)
        nxt = np.full(len(q), -1)
        for t in range(len(frames) - 1):
            g, d, _, _ = first_event(ids[k::2], dev[1][k::2], t, H)
            ok = g >= 2
            nxt[off[t] + np.flatnonzero(ok)] = off[t + g[ok]] + d[ok]
        data.append((q, i, j, x, nxt))
    w = classify(
        np.vstack([d[3] for d in data]),
        np.concatenate([nxt[i] == j for q, i, j, x, nxt in data]),
    )

    def score(cut):
        tp = n = m = 0
        for q, i, j, x, nxt in data:
            z = stitch(q, i, j, x, (w, cut))
            tp += ((z != q) & (z == nxt)).sum()
            n += (z != q).sum()
            m += (nxt >= 0).sum()
        return 2 * tp / max(n + m, 1)

    return w, float(max(np.arange(-5, 2.1, 0.25), key=score))


def stitch_run(dev, peaks, truth, r, gate, prior):
    fit = train_stitch(dev, r, gate)
    rows = []
    for t in range(0, len(peaks), 128):
        frames = peaks[t : t + 128]
        gt = truth[t : t + 128]
        off = np.r_[0, np.cumsum(list(map(len, frames)))]
        q = stitch(*gaps(frames, off, gate, r), fit)
        ids = u.observations(frames, gt, r, False)[1]
        rows.append(evaluate(off, q, np.broadcast_to(prior, (len(q), 3)), ids, gt))
    return fit, rows


def run(root, k, prepared=None):
    cfg, dev, (peaks, truth) = u.prepare(root, k) if prepared is None else prepared
    r = cfg["r"]
    basic = train(dev, r, False)
    joint = train(dev, r, True)
    weights, prior = calibration(dev, r, joint)
    gate = u.train(dev, r, False)[0]
    rows = {a: [] for a in ("adjacent", "links", "joint", "calibrated", "history")}
    sizes = []
    for start in range(0, len(peaks), 128):
        z = slice(start, start + 128)
        frames = peaks[z]
        G = graph(frames, r)
        sizes.append(len(frames))
        results = {
            name: infer(G, joint if name == "joint" else basic, name)
            for name in ("adjacent", "links", "joint")
        }
        q, p = results["joint"]
        results["calibrated"] = q, expit(
            weights[0] + weights[1] * logit(p.clip(1e-5, 1 - 1e-5))
        )
        results["history"] = history(frames, G[0], gate, r), np.broadcast_to(
            prior, p.shape
        )
        ids = u.observations(frames, truth[z], r, False)[1]
        for name, output in results.items():
            rows[name].append(evaluate(G[0], *output, ids, truth[z]))
    fit, rows["stitched"] = stitch_run(dev, peaks, truth, r, gate, prior)
    data = dict(
        stitch_cut=fit[1],
        stitch_weights=fit[0].tolist(),
        gate=gate,
        calibration=weights.tolist(),
        prior=prior.tolist(),
        lengths=sizes,
        summary={key: reduce_rows(r) for key, r in rows.items()},
        blocks=[
            {key: reduce_rows([r[t]]) for key, r in rows.items()}
            for t in range(len(sizes))
        ],
    )

    return include_all(data, truth)


def include_all(data, truth):
    """Count each reference pair present at both times, including detector misses."""
    total = {str(h): 0 for h in LAGS}
    start = 0
    for length, block in zip(data["lengths"], data["blocks"]):
        gt = truth[start : start + length]
        for h in LAGS:
            count = sum(len(u.links(a[:, 0], b[:, 0])[0]) for a, b in zip(gt, gt[h:]))
            for row in block.values():
                identity = row["identity"][str(h)]
                identity["all_truth"] = count
                identity["all_f1"] = (
                    2 * identity["correct"] / max(1, identity["predicted"] + count)
                )
            total[str(h)] += count
        start += length
    assert start == len(truth)
    for row in data["summary"].values():
        for h, count in total.items():
            identity = row["identity"][h]
            identity["all_truth"] = count
            identity["all_f1"] = (
                2 * identity["correct"] / max(1, identity["predicted"] + count)
            )
    return data


def sample_cover(i, j, score, terminal, rng, sweeps=20, start=None):
    """Row Gibbs followed by terminal lifetimes. Finite sweeps are approximate.

    A skip of length d denotes d-1 missed detections. At a free end draw the
    remaining undetected lifetime from the conditional categorical law.
    """
    n = len(terminal)
    q = np.full(n, -1, int) if start is None else start.copy()
    if len(np.unique(q[q >= 0])) != (q >= 0).sum():
        raise ValueError("Reuse of a detection")
    busy = np.zeros(n, bool)
    busy[q[q >= 0]] = True
    perm = np.argsort(i, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=n))]
    for _ in range(sweeps):
        for row in rng.permutation(n):
            if q[row] >= 0:
                busy[q[row]] = False
            ix = perm[ptr[row] : ptr[row + 1]]
            use = ix[~busy[j[ix]]]
            state = np.argmax(np.r_[score[use], 0.0] + rng.gumbel(size=len(use) + 1))
            q[row] = -1 if state == len(use) else j[use[state]]
            if q[row] >= 0:
                busy[q[row]] = True
    life = np.argmax(terminal + rng.gumbel(size=terminal.shape), axis=1)
    return q, np.where(q < 0, life, -1)
