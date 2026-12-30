"""A conditional Schrödinger bridge with a learned tilt of the Brownian fluctuations."""

import json
import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp
from . import mixture_gap as mg
from . import joint_gap as jg
from . import continuous_bridge as cb

SD = cb.END_SD
SIGMA = cb.SIGMA
S = np.arange(1, 4)
K = cb.moments(np.zeros((3, 2)), S, SIGMA, SD)[1]
PIN = SIGMA**2 * mg.C
WHITEN = np.linalg.inv(np.linalg.cholesky(K))
COST = np.linalg.inv(np.linalg.cholesky(PIN))
SEEDS = (9514, 9615, 9616)
SPECS = {"gaussian": (1, 1.0), "free": (3, 0.0), "regularized": (3, 1.0)}


class Tilt(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, n * 7))
        self.n = n

    def forward(self, x):
        a = self.model(x).reshape(len(x), self.n, 7)
        return a[..., 0].log_softmax(1), a[..., 1:].reshape(len(x), self.n, 3, 2) + x[
            :, None, 20:26
        ].reshape(len(x), 1, 3, 2)


def loss(net, x, y, penalty):
    logits, m = net(x)
    residual = torch.as_tensor(WHITEN, dtype=x.dtype) @ (y[:, None] - m)
    nll = -(logits - 0.5 * residual.square().sum((-1, -2))).logsumexp(1)
    # KL on the augmented law (route and path), with a uniform route reference.
    energy = 0.5 * (torch.as_tensor(COST, dtype=x.dtype) @ m).square().sum((-1, -2))
    kl = (logits.exp() * (logits + np.log(net.n) + energy)).sum(1)
    return (nll + penalty * kl).mean()


def fit(x, y, n, penalty, seed):
    torch.manual_seed(seed)
    net = Tilt(n)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.04)
    for _ in range(140):
        opt.zero_grad()
        loss(net, x, y, penalty).backward()
        opt.step()
    return net.eval()


def draw(a, b, p, m, t, n, rng):
    """Draw one route per continuous path, including the correlated endpoints."""
    route = rng.choice(len(p), n, p=np.exp(p - logsumexp(p)))
    t = np.asarray(t)
    H = cb.green(t[:, None], S, 4) @ np.linalg.inv(mg.C)
    return cb.draw(a, b, np.zeros((3, 2)), t, SIGMA, SD, rng, n) + H @ m[route]


def diagnostics(p, m, y, r):
    # Reuse the exact midpoint CDF with the total variance, then score the full
    # six-dimensional density using the correct random-endpoint covariance.
    result = mg.diagnostic((p, m, np.full(p.shape, np.sqrt(K[1, 1]))), y, r)
    z = WHITEN @ (m - y[:, None])
    result[:, 0] = (
        3 * np.log(2 * np.pi)
        + np.linalg.slogdet(K)[1]
        - logsumexp(p - 0.5 * (z * z).sum((2, 3)), axis=1)
    )
    return result


def collect(rows, truth):
    X, Y, contact, blocks = [], [], [], []
    for t, (g, gt) in enumerate(zip(rows, truth)):
        ix, y, _, near = mg.marked(g, gt)
        X.append(mg.features(g, ix))
        Y.append(y)
        contact.append(near)
        blocks.extend([t // 9] * len(ix))
    return torch.cat(X), np.concatenate(Y), np.concatenate(contact), np.array(blocks)


def metrics(z):
    q = np.arange(1, 10) / 10
    rate = (z[:, 3, None] <= q).mean(0)
    return dict(
        n=len(z),
        nll=z[:, 0].mean(),
        rmse_um=np.sqrt(z[:, 1].mean()),
        coverage=rate.tolist(),
        mad=abs(rate - q).mean(),
        separated=z[:, 2].mean(),
    )


@torch.no_grad()
def evaluate(net, X, Y, r):
    p, m = net(X)
    return diagnostics(p.double().numpy(), m.double().numpy(), Y, r)


def study(dev, truth, rows, refs, r):
    x, y, _, _ = collect(dev, truth)
    X, Y, near, blocks = collect(rows, refs)
    y = torch.as_tensor(y, dtype=torch.float32)
    z = diagnostics(np.zeros((len(Y), 1)), np.zeros((len(Y), 1, 3, 2)), Y, r)
    raw = {"brownian": z}
    repeats = {}
    for name, (n, penalty) in SPECS.items():
        results = [evaluate(fit(x, y, n, penalty, seed), X, Y, r) for seed in SEEDS]
        raw[name] = results[0]
        repeats[name] = [metrics(a) for a in results]
    for name, n, penalty in [
        ("learned_free", 3, 0.0),
        ("learned_weak", 3, 0.1),
        ("learned", 3, 1.0),
        ("learned_one", 1, 1.0),
    ]:
        results = [
            knot_eval(train_knots(x, y, penalty, seed, n), X, Y, r) for seed in SEEDS
        ]
        raw[name] = results[0]
        repeats[name] = [metrics(a) for a in results]
    prior = json.loads((cb.OUT / "masked_gap.json").read_text())
    previous = prior["1" if r > 0.2 else "2"]["paths"]
    assert previous["linear"]["n"] == len(Y)
    w = np.random.default_rng(9601).multinomial(11, np.full(11, 1 / 11), size=5000)
    delta = {}
    for key in ("brownian", "free", "gaussian"):
        diff = raw["regularized"][:, 0] - raw[key][:, 0]
        means = (w @ np.bincount(blocks, weights=diff)) / (w @ np.bincount(blocks))
        delta[key] = np.quantile(means, [0.025, 0.975]).tolist()
    for key in ("learned_free", "learned_one", "regularized", "learned_weak"):
        diff = raw["learned"][:, 0] - raw[key][:, 0]
        means = (w @ np.bincount(blocks, weights=diff)) / (w @ np.bincount(blocks))
        delta["learned_minus_" + key] = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(
        training=len(y),
        previous=previous,
        results={k: metrics(v) for k, v in raw.items()},
        contacts={k: metrics(v[near]) for k, v in raw.items()},
        repeats=repeats,
        nll_delta95=delta,
    )


def run(root, k):
    dev, test = jg.sequences(root, k)
    return study(
        [jg.make(dev, t) for t in dev[6]],
        jg.references(dev),
        (jg.make(test, t) for t in test[6][25:]),
        jg.references(test)[25:],
        test[3]["r"],
    )


# Change only the law at the three interior knots. Between knots keep the
# reference fluctuations. Scaling a continuous diffusion everywhere would
# make the path-space relative entropy infinite.
EV, U = np.linalg.eigh(COST @ (K - PIN) @ COST.T)
BASIS = U.T @ COST


def knot_score(p, m, s, y):
    a = torch.as_tensor(BASIS, dtype=y.dtype)
    eig = torch.as_tensor(EV, dtype=y.dtype)
    var = (s / SIGMA).square()[..., None] + eig
    err = (a @ (m - y[:, None])).square().sum(-1)
    return (
        -(p - (0.5 * err / var + var.log()).sum(-1)).logsumexp(1)
        + 3 * np.log(2 * np.pi)
        + np.linalg.slogdet(PIN)[1]
    )


def knot_energy(p, m, s):
    z = torch.as_tensor(COST, dtype=p.dtype) @ m
    v = (s / SIGMA).square()
    energy = 0.5 * z.square().sum((-1, -2)) + 3 * (v - 1 - v.log())
    return (p.exp() * (p + np.log(p.shape[1]) + energy)).sum(1)


def train_knots(x, y, penalty, seed, n=3):
    torch.manual_seed(seed)
    net = mg.Bridge(n)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.04)
    for _ in range(140):
        p, m, s = net(x)
        opt.zero_grad()
        (knot_score(p, m, s, y) + penalty * knot_energy(p, m, s)).mean().backward()
        opt.step()
    return net.eval()


def sample_knots(a, b, law, t, n, rng):
    p, m, s = law
    t = np.asarray(t, float)
    if (t < 0).any() or (t > 4).any() or np.any(np.diff(t) <= 0):
        raise ValueError("Increasing times in [0,4] required")
    route = rng.choice(len(p), n, p=np.exp(p - logsumexp(p)))
    grid = np.unique(np.r_[0, t, 1, 2, 3, 4])
    ref = cb.draw(a, b, np.zeros((3, 2)), grid, SIGMA, SD, rng, n)
    knot = ref[:, np.searchsorted(grid, S)]
    line = ref[:, 0:1] + S[:, None] / 4 * (ref[:, -1:] - ref[:, 0:1])
    correction = m[route] + (s[route, None, None] / SIGMA - 1) * (knot - line)
    return (
        ref[:, np.searchsorted(grid, t)]
        + (cb.green(t[:, None], S, 4) @ np.linalg.inv(mg.C)) @ correction
    )


@torch.no_grad()
def knot_eval(net, X, Y, r):
    p, m, s = [v.double() for v in net(X)]
    sd = np.sqrt(s.numpy() ** 2 + K[1, 1] - PIN[1, 1])
    z = mg.diagnostic((p.numpy(), m.numpy(), sd), Y, r)
    z[:, 0] = knot_score(p, m, s, torch.from_numpy(Y)).numpy()
    return z
