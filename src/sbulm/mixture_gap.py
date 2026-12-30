"""Non-Gaussian conditional path laws for masked four-step gaps."""

import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp
from scipy.stats import ncx2
from . import joint_gap as jg
from .joint_gap import ub, u

# Conditional on fixed observed endpoints, a single persistent route is
# drawn per gap, then continuous pinned Brownian fluctuations along that route.
C = ub.green(ub.S[:, None], ub.S, 4)
L = np.linalg.cholesky(C)
INV = np.linalg.inv(L)
CONST = 3 * np.log(2 * np.pi) + np.linalg.slogdet(C)[1]


def marked(g, truth):
    # Score the same endpoints across all path laws, including ambiguous pairs.
    a, b = g.a[:, 4] == 0, g.b[:, 4] == 0
    x = np.full(len(a), -1)
    y = np.full(len(b), -1)
    x[a] = u.match(g.a[a], truth[0], g.r)[0]
    y[b] = u.match(g.b[b], truth[-1], g.r)[0]
    ix = np.flatnonzero((x[g.i] >= 0) & (x[g.i] == y[g.j]))
    ids = x[g.i[ix]]
    target = np.full((len(ids), 3, 2), np.nan)
    for t in range(3):
        _, p, q = np.intersect1d(ids, truth[t + 1][:, 0], return_indices=True)
        target[p, t] = truth[t + 1][q, 1:] / g.r
    use = np.isfinite(target).all((1, 2))
    # Ambiguity proxy based only on nearby competing detections.
    d = jg.cKDTree(g.b[b, :2]).query(g.b[g.j[ix], :2], k=2)[0][:, 1]
    near = jg.cKDTree(truth[2][:, 1:]).query(target[use, 1] * g.r, k=2)[0][:, 1]
    return ix[use], target[use] - g.line[ix[use]], (d[use] < 2 * g.r), near < g.r


def features(g, ix):
    v = (g.b[g.j[ix], :2] - g.a[g.i[ix], :2]) / g.r
    return torch.tensor(
        np.column_stack(
            [v / 3, g.patch[ix] / 3, g.prior[ix].reshape(len(v), 6), g.x[ix, :7] / 4]
        ),
        dtype=torch.float32,
    )


class Bridge(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, k * 8))
        self.k = k

    def forward(self, x):
        q = self.net(x).reshape(len(x), self.k, 8)
        p = q[..., 0].log_softmax(1)
        # A path-level scale preserves the cross-frame covariance.
        s = 0.12 + 1.6 * q[..., 1].sigmoid()
        mu = x[:, None, 20:26].reshape(-1, 1, 3, 2) + q[..., 2:].reshape(
            len(x), self.k, 3, 2
        )
        return p, mu, s


def train(rows, truth, k):
    xs, ys = [], []
    for g, t in zip(rows, truth):
        ix, y, _, _ = marked(g, t)
        xs.append(features(g, ix))
        ys.append(y)
    torch.manual_seed(9514)
    net = Bridge(k)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.04)
    x = torch.cat(xs)
    y = torch.tensor(np.concatenate(ys), dtype=torch.float32)
    A = torch.tensor(INV, dtype=torch.float32)
    for _ in range(140):
        p, m, s = net(x)
        q = (A @ (m - y[:, None])).square().sum((-1, -2))
        loss = -(p - 0.5 * q / s.square() - 6 * s.log()).logsumexp(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, g, ix=slice(None)):
    return tuple(a.numpy().astype(float) for a in net(features(g, ix)))


def draw(start, end, law, times, n, rng):
    """Independent draws, one mixture index per whole trajectory."""
    p, m, s = law
    t = np.asarray(times, float)
    if np.any((t < 0) | (t > 4)) or np.any(np.diff(t) <= 0):
        raise ValueError("Query times must increase in [0,4]")
    route = rng.choice(len(p), n, p=np.exp(p - logsumexp(p)))
    H = ub.green(t[:, None], ub.S, 4) @ np.linalg.inv(C)
    line = start + (end - start) * t[:, None] / 4
    path = line + H @ m[route]
    use = (t > 0) & (t < 4)
    cov = ub.green(t[use, None], t[use], 4)
    path[:, use] += s[route, None, None] * (
        np.linalg.cholesky(cov) @ rng.normal(size=(n, use.sum(), 2))
    )
    return path


def valley(law):
    """Sufficient check for separated peaks in a 1D midpoint projection."""
    logp, m, s = law
    w = np.exp(logp)
    out = np.zeros(len(w), bool)
    for i in range(w.shape[1]):
        for j in range(i):
            v = m[:, i, 1] - m[:, j, 1]
            d = np.linalg.norm(v, axis=1)
            use = (
                (w[:, i] > 0.1)
                & (w[:, j] > 0.1)
                & (d > 2 * np.maximum(s[:, i], s[:, j]))
            )
            if not use.any():
                continue
            proj = np.einsum(
                "bki,bi->bk", m[use, :, 1] - m[use, j, None, 1], v[use] / d[use, None]
            )

            def den(h):
                return (
                    (w[use] / s[use])
                    * np.exp(-0.5 * ((proj - d[use, None] * h) / s[use]) ** 2)
                ).sum(1)

            out[use] |= den(0.5) < 0.95 * np.minimum(den(0), den(1))
    return out


def diagnostic(law, y, r):
    p, m, s = law
    err = (INV @ (m - y[:, None])) ** 2
    nll = CONST - logsumexp(p - 0.5 * err.sum((2, 3)) / s**2 - 6 * np.log(s), axis=1)
    mean = (np.exp(p)[..., None, None] * m).sum(1)
    mse = ((y[:, 1] - mean[:, 1]) ** 2).sum(1) * (1000 * r) ** 2
    # Probability content of the smallest disk around the posterior mean
    # that contains the true midpoint. C[1,1] equals one.
    d2 = ((y[:, 1] - mean[:, 1]) ** 2).sum(1)
    nc = ((m[:, :, 1] - mean[:, None, 1]) ** 2).sum(2) / s**2
    pit = (np.exp(p) * ncx2.cdf(d2[:, None] / s**2, 2, nc)).sum(1)
    return np.stack([nll, mse, valley(law), pit], 1)


def augment(g, law):
    # Integrate visible-frame amplitudes near each mode and include dispersion.
    p, m, s = law
    w = np.exp(p)
    a = []
    for l, t in enumerate([0, 2]):
        h = g.line[:, None, t] + m[:, :, t]
        z = ub.read(g.field[l], h.reshape(-1, 2), g.grid, g.r).reshape(w.shape)
        a.append((z * w).sum(1))
    d = ((m[:, :, 1] - (w[:, :, None] * m[:, :, 1]).sum(1, keepdims=True)) ** 2).sum(-1)
    return np.column_stack(
        [g.x, *a, np.minimum(*a), abs(a[0] - a[1]), ((d + 2 * s**2) * w).sum(1)]
    )


def train_link(rows, truth, net):
    xs = [augment(g, predict(net, g)) for g in rows]
    w = ub.classify(
        np.concatenate(xs),
        np.concatenate([jg.labels(g, t) for g, t in zip(rows, truth)]),
    )
    h = jg.tune(rows, truth, [x @ w for x in xs])
    return w, h


def anchored(law):
    """Equal-weight contamination by the known Brownian reference law."""
    logp, m, s = law
    return (
        np.column_stack([logp, np.zeros(len(m))]) - np.log(2),
        np.concatenate([m, np.zeros_like(m[:, :1])], 1),
        np.column_stack([s, np.full(len(s), 0.48)]),
    )
