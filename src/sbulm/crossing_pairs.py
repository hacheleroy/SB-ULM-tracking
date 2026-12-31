"""Learn simultaneous suffix transpositions from simulated identities."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from .splice_fit import save
from .retention_law import OUT, read


def load(cache, k):
    return [dict(np.load(cache / f"{k}_{t}.npz")) for t in range(0, 489, 12)]


def truth(r):
    return np.where(r["y"] >= 0, r["y"] + r["off"][4:12], -1)


def candidates(r):
    """Closest observations bracketing a cut, interpolated only to find neighbours."""
    f = r["f"]
    x = r["points"]
    rows = []
    for cut in range(3, 11):
        ids = np.flatnonzero((f[:, cut + 1 :] >= 0).any(1))
        if len(ids) < 2:
            continue
        a = f[ids]
        t = np.arange(12)
        left = np.where((a >= 0) & (t <= cut), t, -1)
        right = np.where((a >= 0) & (t > cut), t, 12)
        l0, l = np.sort(left)[:, -2:].T
        h, h1 = np.sort(right)[:, :2].T

        def point(index):
            return x[a[np.arange(len(a)), index.clip(0, 11)]]

        p, q = point(l), point(h)
        u = (
            (p[:, :2] - point(l0)[:, :2])
            / np.maximum(1, l - l0)[:, None]
            * (l0 >= 0)[:, None]
        )
        v = (
            (point(h1)[:, :2] - q[:, :2])
            / np.maximum(1, h1 - h)[:, None]
            * (h1 < 12)[:, None]
        )
        center = p[:, :2] + (q[:, :2] - p[:, :2]) * ((cut + 0.5 - l) / (h - l))[:, None]
        i, j = cKDTree(center).query_pairs(8.0, output_type="ndarray").T
        if not len(i):
            continue

        def norm(z):
            return np.linalg.norm(z, axis=1)

        def link(a, b):
            dt = h[b] - l[a]
            speed = (q[b, :2] - p[a, :2]) / dt[:, None]
            return np.column_stack(
                [
                    dt,
                    norm(speed),
                    norm(speed - u[a]),
                    norm(speed - v[b]),
                    norm(u[a] - v[b]),
                    abs(p[a, 3] - q[b, 3]),
                    abs(p[a, 2] - q[b, 2]),
                    (l0[a] >= 0) & (h1[b] < 12),
                ]
            )

        def pair(a, b):
            return np.c_[a + b, np.abs(a - b)]

        old = pair(link(i, i), link(j, j))
        new = pair(link(i, j), link(j, i))
        feat = np.c_[
            np.log1p(old),
            np.log1p(new),
            np.log1p(new) - np.log1p(old),
            norm(center[i] - center[j]) / 8,
            (cut - 3 + np.zeros(len(i))) / 8,
        ]
        rows.append(np.c_[ids[i], ids[j], np.full(len(i), cut - 3), feat])
    z = np.vstack(rows) if rows else np.empty((0, 53))
    return z[:, :3].astype(int), z[:, 3:].astype("f")


def labels(r, e):
    i, j, t = e.T
    a = r["f"][:, 4:]
    y = truth(r)

    def hits(i, j):
        return ((a[i] == y[j]) & (y[j] >= 0) & (np.arange(8) >= t[:, None])).sum(1)

    return hits(i, j) + hits(j, i) - hits(i, i) - hits(j, j)


def apply(a, e, score, cut):
    """Each track can take part in at most one exchange."""
    z = a.copy()
    used = set()
    chosen = []
    for k in np.argsort(-score, kind="stable"):
        if score[k] <= cut:
            break
        i, j, t = e[k]
        if i in used or j in used:
            continue
        z[[i, j], t:] = a[[j, i], t:]
        used.update([i, j])
        chosen.append(k)
    return z, np.asarray(chosen, int)


def model():
    return nn.Sequential(nn.Linear(50, 24), nn.SiLU(), nn.Linear(24, 1))


def predict(net, x):
    with torch.no_grad():
        return net(torch.tensor(x)).flatten().numpy()


def train(data):
    torch.manual_seed(146)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    x = torch.tensor(np.vstack([r[1] for r in data[:30]]))
    y = torch.tensor(np.concatenate([r[2] for r in data[:30]]), dtype=torch.float32)
    best = -np.inf
    history = []
    for epoch in range(25):
        for ix in torch.randperm(len(x)).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[ix]).flatten(), (y[ix] > 0).float(), weight=y[ix].abs()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = [predict(net, x) for _, x, _, _ in data[31:]]
        gains = []
        for c in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 1e6]:
            gains.append(
                (
                    int(
                        sum(
                            y[apply(a, e, s, c)[1]].sum()
                            for (e, _, y, a), s in zip(data[31:], scores)
                        )
                    ),
                    c,
                )
            )
        gain, cut = max(gains)
        history.append(gain)
        if gain > best:
            best = gain
            result = dict(weights=save(net), epoch=epoch + 1, cut=cut)
    return dict(result, dev_history=history, n=len(y), beneficial=int((y > 0).sum()))


def restore(d):
    net = model()
    net.load_state_dict({k: torch.tensor(v) for k, v in d["weights"].items()})
    return net.eval()


def counts(z, y):
    hit = (z == y) & (y >= 0)
    return np.stack([hit.sum(0), (z >= 0).sum(0), (y >= 0).sum(0)]).tolist()


def compare(z, y, base):
    changed = z != base
    win = changed & (y == z) & (y >= 0)
    lost = changed & (y == base) & (y >= 0)
    return dict(
        counts=counts(z, y),
        gain=int(win.sum()),
        replaced=int((win & (base >= 0)).sum()),
        lost=int(lost.sum()),
    )


def main(cache):
    torch.set_num_threads(1)
    data = {}
    fits = {}
    for k in [1, 2]:
        data[k] = []
        for r in load(cache, k):
            e, x = candidates(r)
            data[k].append((e, x, labels(r, e), r["f"][:, 4:]))
        fits[k] = train(data[k])
        print(k, {key: v for key, v in fits[k].items() if key != "weights"}, flush=True)
    rows = []
    for k in [1, 2]:
        d = fits[3 - k]
        net = restore(d)
        for j, (r, (e, x, y, a)) in enumerate(zip(load(cache, k), data[k])):
            scores = predict(net, x)
            stats = dict(k=k, start=12 * j, n=len(e), beneficial=int((y > 0).sum()))
            for name, s, c in [
                ("physical", scores, np.inf),
                ("learned", scores, d["cut"]),
                ("zero", scores, 0.0),
                ("oracle", y.astype(float), 0.0),
            ]:
                z, ix = apply(a, e, s, c)
                stats[name] = dict(pairs=len(ix), **compare(z, truth(r), a))
                assert stats[name]["gain"] - stats[name]["lost"] == y[ix].sum()
            rows.append(stats)
    (OUT / "crossing_pairs.json").write_text(
        json.dumps(dict(fits=fits, rows=rows)) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
