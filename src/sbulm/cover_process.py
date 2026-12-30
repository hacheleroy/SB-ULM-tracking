"""Autoregressive likelihood over exclusive path covers of observed fragments."""

import numpy as np
import torch
from torch import nn
from . import fragment_movies as fm
from .local_memory import unit


def scenes(root, code, phase, mode="faint", copies=1):
    data = fm.nd.movie(root, code)
    fields, psf = fm.backgrounds(data)
    pool = fm.phase_pool(root, code)
    rows = []
    for rep in range(copies):
        for k in (4, 8):
            for idx, field in enumerate(fields):
                seed = 10200000 + 10000 * code + 1000 * rep + 100 * k + idx
                movie, target = fm.simulate(field, psf, pool, k, seed, mode)
                g = fm.graph(movie, phase)
                g.update(pos=movie.pos, coef=movie.coef, variance=movie.variance)
                rows.append((g, target, k))
    return rows


def previous(y):
    pred = np.full(len(y), -1)
    pred[y[y >= 0]] = np.flatnonzero(y >= 0)
    return pred


def features(g, e, p):
    """p is the chosen predecessor of each source. -1 denotes a birth."""
    src, dest = g["i"], g["j"]
    i, j = src[e], dest[e]
    n = len(g["start"])
    x = g["pos"]
    v = (x[:, 2] - x[:, 0]) / 2
    c = g["coef"]
    z = unit(c[:, 1:] * c[:, :-1].conj()).mean(1)
    m = g["motion"]
    # Competition for a head, using only the observed geometry.
    prox = np.exp(-0.5 * m[:, 2])
    others = np.bincount(dest, prox, minlength=n)[j] - prox[e]
    crowd = np.bincount(src, prox, minlength=n)[i] - prox[e]
    valid = p >= 0

    def norm(a):
        return np.log1p((a * a).sum(-1) / 0.04)

    def slope(a, b):
        return (x[b, 1] - x[a, 1]) / (g["start"][b] - g["start"][a]).clip(min=1)[
            :, None
        ]

    step = slope(i, j)
    past = slope(p, i)
    geo = np.column_stack(
        [
            np.log1p(m[e, :3]),
            m[e, 3:],
            norm(step - v[i]),
            norm(step - v[j]),
            np.log1p(others),
            np.log1p(crowd),
            g["start"][i] / 48,
            g["start"][j] / 48,
        ]
    )
    if "hint" in g:
        geo = np.column_stack([geo, g["hint"][e]])
    history = (
        np.column_stack(
            [
                valid,
                norm(past - step),
                norm(v[p] - v[j]),
                norm(past - v[i]),
                norm(past - v[j]),
            ]
        )
        * valid[:, None]
    )
    acoustic = np.column_stack(
        [
            g["amplitude"][e],
            g["full"][e],
            g["hold"][e, :2],
            z[i].real,
            z[j].real,
            abs(z[i]),
            abs(z[j]),
        ]
    )
    past_iq = (
        np.column_stack(
            [
                (unit(c[p, 2]) * unit(c[j, 0]).conj()).real,
                (unit(c[p, 2]) * unit(c[i, 0]).conj()).real,
            ]
        )
        * valid[:, None]
    )
    return geo, history, acoustic, past_iq


def inputs(parts, kind):
    geo, interval, signal, memory = parts
    if kind == "amplitude":
        return np.hstack([geo, interval, signal[:, :4]])
    if kind == "motion":
        return np.hstack([geo, interval])
    if kind == "static":
        return np.hstack([geo, signal])
    if kind != "joint":
        raise ValueError(kind)
    return np.hstack([geo, interval, signal, memory])


def teacher(g, y):
    """The truth enters only as the prefix and as the next-choice target."""
    i, j = g["i"], g["j"]
    pred = previous(y)
    available = (pred[j] < 0) | (pred[j] >= i)
    e = np.flatnonzero(available)
    selected = y[i[e]] == j[e]
    if selected.sum() != np.count_nonzero(y >= 0):
        raise ValueError("Cover outside candidate support")
    return features(g, e, pred[i[e]]), i[e], selected


class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = nn.Sequential(
            nn.Linear(dim, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return (
            self.net(((x - self.mean) / self.sd).clamp(-5, 5)).flatten().clamp(-24, 20)
        )


def fit(rows, kind, epochs=32):
    torch.manual_seed(1050)
    rng = np.random.default_rng(1051)
    data = []
    for g, y, _ in rows:
        parts, i, hit = teacher(g, y["next"])
        data.append((inputs(parts, kind), i, hit, len(g["start"])))
    X = torch.tensor(np.vstack([a[0] for a in data]), dtype=torch.float32)
    net = Expert(X.shape[1])
    net.mean.copy_(X.mean(0))
    net.sd.copy_(X.std(0).clamp_min(0.04))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.02)
    for _ in range(epochs):
        for block in np.array_split(rng.permutation(len(data)), 12):
            xs, ii, hit, ns = zip(*(data[b] for b in block))
            idx = torch.as_tensor(
                np.concatenate([i + o for i, o in zip(ii, np.cumsum([0, *ns]))])
            )
            s = net(torch.as_tensor(np.vstack(xs), dtype=torch.float32))
            den = torch.ones(sum(ns)).index_add(0, idx, s.exp())
            # Conditional softmax with stop logit zero. Each training example
            # contributes its entire cover log likelihood, including stops.
            loss = (den.log().sum() - s[np.concatenate(hit)].sum()) / len(den)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@torch.no_grad()
def expert_prob(net, kind, parts, idx, n):
    s = net(torch.as_tensor(inputs(parts, kind), dtype=torch.float32)).double().numpy()
    w = np.exp(s)
    den = 1 + np.bincount(idx, w, minlength=n)
    return w / den[idx], 1 / den


def conditional(net, kind, g, y):
    data, i, hit = teacher(g, y)
    p, stop = expert_prob(net, kind, data, i, len(y))
    stop[i[hit]] = p[hit]
    return stop


def reliability(g):
    """Observable fragment quality and local/scene phase stability."""
    c = g["coef"]
    z = unit(c[:, 1:] * c[:, :-1].conj()).mean(1)
    noise = np.log1p(g["variance"].mean(1))
    amp = abs(c).mean(1)
    adj = abs(g["start"][:, None] - g["start"][None, :]) <= 6
    return np.column_stack(
        [
            z.real,
            abs(z),
            np.log1p(amp),
            noise,
            abs(c).std(1) / (amp + 1),
            adj @ z.real / adj.sum(1),
            np.full(len(z), z.real.mean()),
            np.full(len(z), abs(z).mean()),
        ]
    )


def fit_gate(rows, experts, fallback="motion"):
    from scipy.optimize import minimize
    from scipy.special import expit

    data = []
    for g, y, _ in rows:
        ps = [conditional(experts[k], k, g, y["next"]) for k in (fallback, "joint")]
        data.append(np.column_stack([reliability(g), *ps]))
    v = np.vstack(data)
    a, b = v[:, -2:].T
    raw = v[:, :-2]
    m = raw.mean(0)
    sd = raw.std(0).clip(min=0.03)
    X = np.column_stack([np.ones(len(raw)), ((raw - m) / sd).clip(-5, 5)])

    def objective(w):
        r = expit(X @ w)
        p = (1 - r) * a + r * b
        return (
            -np.log(p).mean() + 0.0001 * (w @ w),
            X.T @ ((a - b) * r * (1 - r) / p) / len(p) + 0.0002 * w,
        )

    result = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return m, sd, result.x


def gate(g, fit):
    from scipy.special import expit

    m, sd, w = fit
    p = expit(w[0] + ((reliability(g) - m) / sd).clip(-5, 5) @ w[1:])
    return np.where(p < 0.1, 0.0, p)


@torch.no_grad()
def tables(g, experts):
    """Precompute scores for every feasible predecessor, tail and head."""
    n = len(g["start"])
    i, j = g["i"], g["j"]
    incoming = np.zeros((n, n + 1), bool)
    incoming[j, i] = True
    incoming[:, n] = True
    e, p = np.where(incoming[i])
    data = features(g, e, np.where(p == n, -1, p))
    out = []
    for kind, net in experts.items():
        col = net(torch.as_tensor(inputs(data, kind), dtype=torch.float32))
        z = np.zeros((n, n + 1, n + 1))
        z[i[e], p, j[e]] = np.exp(col.double().numpy())
        z[:, :, -1] = 1.0
        out.append(z)
    return np.stack(out)


def generate(g, experts, weights, draws, rng):
    """Sample normalized categorical decisions, removing occupied heads."""
    if tuple(experts) not in [
        ("motion", "static", "joint"),
        ("motion", "static", "joint", "amplitude"),
    ]:
        raise ValueError("Expert order")
    scores = tables(g, experts)
    n = len(g["start"])
    k = len(experts)
    methods = len(weights) + k
    result = np.full((methods, draws, n), -1, int)
    predecessor = np.full((methods, draws, n + 1), n, int)
    random = rng.random((n, 1, draws, 1))
    for i in range(n):
        free = predecessor == n
        free[:, :, -1] = True
        # For a mixture, both experts see the very same sampled prefix.
        law = scores[np.arange(k)[:, None], i, predecessor[:k, :, i]] * free[:k]
        law /= law.sum(-1, keepdims=True)
        mix = []
        for m, (fallback, r) in enumerate(weights, k):
            ab = scores[[fallback, 2], i][:, predecessor[m, :, i]] * free[m]
            ab /= ab.sum(-1, keepdims=True)
            mix.append((1 - r[i]) * ab[0] + r[i] * ab[1])
        prob = np.concatenate([law, np.array(mix)]) if mix else law
        z = (prob.cumsum(-1) < random[i]).sum(-1).clip(max=n)
        result[:, :, i] = np.where(z == n, -1, z)
        predecessor[np.arange(methods)[:, None], np.arange(draws), z] = i
    return result


def lookahead(g):
    """Geometry-only messages on the whole candidate graph, before sampling."""
    from .open_transport import project

    i, j = g["i"], g["j"]
    n = len(g["start"])
    potential = 6.5 - np.log1p(g["motion"][:, :3]) @ np.array([0.8, 0.5, 1.8])
    edge, stop, birth = [
        a.numpy()
        for a in project(
            torch.tensor(potential), (torch.tensor(i), torch.tensor(j), n), steps=48
        )
    ]
    A = np.zeros((n, n))
    A[i, j] = edge
    # Remaining contenders after this choice. Earlier tails cannot return.
    later = A[::-1].cumsum(0)[::-1][i, j] - edge
    g["hint"] = np.log(
        np.maximum(
            1.0e-7,
            np.column_stack(
                [edge, stop[i], birth[j], later + birth[j], edge / (later + birth[j])]
            ),
        )
    )
    return g
