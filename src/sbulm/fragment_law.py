"""An exclusive distribution on optional links between frozen track fragments."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch import nn
from . import long_returns as lr


@dataclass
class Graph:
    off: np.ndarray
    q: np.ndarray
    i: np.ndarray
    j: np.ndarray
    X: np.ndarray


def patches(frames, raw, grid, r):
    """Unit-norm contrast patches on the original magnitude images."""
    origin, step = grid
    dx, dz = np.meshgrid(np.arange(-2, 3) * r, np.arange(-2, 3) * r)
    result = []
    for frame, a in zip(raw, frames, strict=True):
        x, z = (a[:, :2] - origin).T
        patch = map_coordinates(
            frame,
            [(z[:, None] + dz.ravel()) / step[1], (x[:, None] + dx.ravel()) / step[0]],
            order=1,
            mode="nearest",
            output=np.float32,
        )
        patch -= patch.mean(1, keepdims=True)
        result.append(
            patch / np.maximum(1e-6, np.linalg.norm(patch, axis=1, keepdims=True))
        )
    return np.vstack(result)


def graph(frames, raw, grid, r, gate, shift=0):
    off = np.r_[0, np.cumsum(list(map(len, frames)))]
    q, i, j, x = lr.gaps(frames, off, gate, r, shift)
    p = np.full(len(q), -1)
    p[q[q >= 0]] = np.flatnonzero(q >= 0)
    a = np.vstack(frames)
    pos = a[:, :2] / r
    patch = patches(frames, raw, grid, r)

    def corr(b, c):
        return np.einsum("ij,ij->i", patch[b], patch[c])

    h = x[:, 1:2] + 2
    v = (pos[j] - pos[i]) / h

    def side(idx, prev, sign):
        first = prev[idx].clip(0)
        second = prev[first].clip(0)
        valid = prev[idx] >= 0
        ready = valid & (prev[first] >= 0)
        acc = pos[idx] - 2 * pos[first] + pos[second]
        extrap = pos[idx] - pos[first] + 0.5 * (h + 1) * acc

        def norm(b):
            return ready * np.log1p(np.linalg.norm(b, axis=1))

        return [ready, norm(acc), norm(extrap - sign * v)], valid * corr(idx, first)

    left, ca = side(i, p, 1)
    right, cb = side(j, q, -1)
    X = np.column_stack(
        [
            x,
            np.full(len(i), r),
            *left,
            *right,
            corr(i, j),
            ca,
            cb,
            np.minimum(a[i, 3], a[j, 3]),
            abs(a[i, 2] - a[j, 2]),
        ]
    )
    return Graph(off, q, i, j, X.astype("f"))


def labels(g, ids, truth):
    # A missing true successor in the candidate set maps to the null outcome.
    nxt = np.full(len(g.q), -1)
    for t in range(len(ids) - 1):
        lag, d, _, _ = lr.first_event(ids, truth, t, lr.H)
        ok = lag >= 2
        nxt[g.off[t] + np.flatnonzero(ok)] = g.off[t + lag[ok]] + d[ok]
    return nxt


def train(examples, features):
    # Composite row and column choice loss with a private zero-logit stop.
    X = torch.from_numpy(np.vstack([g.X[:, features] for g, _ in examples]))
    mu = X.mean(0)
    sd = X.std(0, unbiased=False).clamp_min(0.03)
    X = ((X - mu) / sd).clamp(-4, 4)
    y = torch.from_numpy(np.concatenate([n[g.i] == g.j for g, n in examples]))
    offsets = np.cumsum([0] + [len(g.q) for g, _ in examples])
    groups = [
        torch.from_numpy(
            np.concatenate(
                [getattr(g, key) + o for o, (g, _) in zip(offsets, examples)]
            )
        )
        for key in ("i", "j")
    ]
    nets = []
    for seed in (170, 171, 172):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(X.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.08)
        for _ in range(100):
            s = net(X).flatten()
            loss = -s[y].sum()
            for idx in groups:
                loss = (
                    loss
                    + 0.5
                    * torch.log1p(
                        torch.zeros(int(offsets[-1])).index_add(0, idx, s.exp())
                    ).sum()
                )
            loss = loss / len(X) + 0.0005 * sum(
                w.square().sum() for w in net.parameters()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        nets.append(net.eval())

    @torch.no_grad()
    def predict(g):
        z = ((torch.from_numpy(g.X[:, features]) - mu) / sd).clamp(-4, 4)
        return torch.stack([net(z).flatten() for net in nets]).mean(0).double().numpy()

    return predict


def decide(g, score, cut):
    return lr.stitch(g.q, g.i, g.j, score[:, None], (np.ones(1), cut))


def thresholds(examples, model):
    # Same demo-only edge F1 objective for a fixed energy cutoff and
    # for the adaptive margin incorporating alternative tails and heads.
    inputs = []
    for g, n in examples:
        s = model(g)
        p, _ = lr.beliefs(g.i, g.j, s, len(g.q))
        inputs.append((g, n, s, p))

    def best(index, grid):
        def f1(c):
            tp = den = 0
            for row in inputs:
                g, n = row[:2]
                q = decide(g, row[index], c)
                tp += ((q != g.q) & (q == n)).sum()
                den += (n >= 0).sum() + (q != g.q).sum()
            return 2 * tp / max(den, 1)

        return float(max(grid, key=f1))

    return best(2, np.arange(-6, 3.1, 0.25)), best(3, np.arange(0.01, 1, 0.01))


def calibration(g, n, p, stop):
    eligible = np.unique(g.i)
    hit = n[g.i] == g.j
    matched = np.bincount(g.i[hit], minlength=len(n)) > 0
    true = np.where(matched, 0.0, stop)
    true[g.i[hit]] = p[hit]
    brier = 1 - 2 * true + stop**2 + np.bincount(g.i, p**2, minlength=len(n))
    return dict(
        tails=len(eligible),
        positive=int(hit.sum()),
        expected=float(p.sum()),
        nll=float(-np.log(true[eligible]).mean()),
        brier=float(brier[eligible].mean()),
        link_nll=float(-np.log(p[hit]).mean()) if hit.any() else None,
    )


def arbitrate(physical, neural, probability, seed=120):
    """Compare whole alternating components on the bipartite graph.

    Every removed physical edge costs one. A neural edge earns its expected
    gain over abstention (2p-1). A physical edge replaced at the same source
    costs the residual 1-p instead, a conservative proxy for its correctness.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(physical)
    diff = physical != neural
    rows, cols = [], []
    for q in (physical, neural):
        a = np.flatnonzero(diff & (q >= 0))
        rows.append(a)
        cols.append(q[a] + n)
    a, b = np.concatenate(rows), np.concatenate(cols)
    A = csr_matrix((np.ones(len(a)), (a, b)), shape=(2 * n, 2 * n))
    size, comp = connected_components(A, directed=False)
    src = comp[:n]
    gain = np.where(neural >= 0, 2 * probability - 1, 0.0) - (physical >= 0) * (
        1 - probability
    )
    margin = np.bincount(src, weights=diff * gain, minlength=size)
    take = diff & (margin[src] > 0)
    # Shuffle whole decisions within groups of the same number of
    # changed source rows. This preserves the exact switch budget.
    count = np.bincount(src[diff], minlength=size)
    rng = np.random.default_rng(seed)
    control = margin > 0
    for length in np.unique(count[count > 0]):
        group = np.flatnonzero(count == length)
        control[group] = rng.permutation(control[group])
    random = diff & control[src]
    assert random.sum() == take.sum()
    return (
        np.where(take, neural, physical),
        np.where(random, neural, physical),
        dict(
            disagreements=int(diff.sum()),
            switched=int(take.sum()),
            components=len(np.unique(src[diff])),
            adopted=int((margin > 0).sum()),
        ),
    )


def hybrid(frames, r, model, physical):
    G = lr.graph(frames, r)
    with torch.no_grad():
        scores = model[0](G)[0].numpy()
    i, j = G[1].numpy(), G[2].numpy()
    neural = lr.u.assign(len(physical), len(physical), i, j, scores)
    p, _ = lr.beliefs(i, j, scores, len(neural))
    chosen = neural[i] == j
    prob = np.zeros(len(neural))
    prob[i[chosen]] = p[chosen]
    return arbitrate(physical, neural, prob)
