"""Variable-size IQ bridge on repeated, coherently superposed encounters."""

import itertools, json, sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .overlap_posterior import GRID, render
from .coherent_paths import OUT, track, phase_series

L = 8
STAGES = 4
T = STAGES * L


def arms(n):
    angle = torch.arange(n) * (2 * torch.pi / n)
    axis = torch.stack([angle.cos(), angle.sin()], 1)
    r = 4.4 * torch.sin((torch.arange(T) % L + 0.5) * torch.pi / L)
    r[:4] = r[3]
    r[-4:] = r[3]
    return r[:, None, None] * axis


def scenes(pool, n, b, seed, gaps=True):
    rng = np.random.default_rng(seed)
    t = torch.linspace(-1, 1, T)[None, :, None, None]
    offset = torch.Tensor(rng.uniform(-0.72, 0.72, (b, 1, 1, 2)))
    drift = torch.Tensor(rng.uniform(-0.55, 0.55, (b, 1, 1, 2)))
    jitter = torch.Tensor(rng.normal(size=(b, STAGES, n, 2)) * 0.42).repeat_interleave(
        L, 1
    )
    base = arms(n)
    x = base + offset + t * drift + jitter * base.norm(dim=-1, keepdim=True) / 4.4
    ids = torch.tensor(
        np.stack([[rng.permutation(n) for _ in range(b)] for _ in range(STAGES)], 1)
    )
    ph = phase_series(pool, T, b * n, rng).T.reshape(b, n, T).transpose(0, 2, 1)
    z = torch.tensor(np.exp(1j * ph), dtype=torch.cfloat)
    visible = torch.ones(b, T, n, dtype=torch.bool)
    for k in range(1, STAGES):
        who = torch.tensor(rng.integers(n, size=b))
        radius = torch.tensor(rng.integers(1, 4, size=b))
        if gaps == "all":
            visible[:, k * L - 1 : k * L + 1, :] = False
        elif gaps:
            visible[torch.arange(b), :, who] = (
                torch.arange(T)[None, :] - k * L + 0.5
            ).abs() > radius[:, None]
    index = ids.repeat_interleave(L, 1)
    spots = (z * visible).gather(2, index)
    y = torch.cat(
        [
            render(a, d, torch.tensor([1.32, 0.86]))
            for a, d in zip(x.split(24), spots.split(24))
        ]
    )
    noise = torch.Tensor(rng.normal(size=(*y.shape, 2)))
    return y + 0.16 * torch.view_as_complex(noise), x, visible.gather(2, index), ids


@lru_cache(None)
def permutations(n):
    p = torch.tensor(list(itertools.permutations(range(n))))
    return F.one_hot(p, n).float().flatten(1)


def distribution(edge):
    n = edge.shape[-1]
    bank = permutations(n)
    logits = edge.flatten(-2) @ bank.T
    marginal = (logits.softmax(-1) @ bank).reshape_as(edge)
    return logits, marginal


def target(ids):
    return (ids[:, :-1, :, None] == ids[:, 1:, None, :]).float()


def compose(m):
    p = m[:, 0]
    for j in range(1, m.shape[1]):
        p = p @ m[:, j]
    return p


def draw(edge, k):
    ll, _ = distribution(edge)
    n = edge.shape[-1]
    j = torch.distributions.Categorical(logits=ll).sample((k,))
    m = permutations(n)[j].reshape(k, *edge.shape)
    path = [torch.eye(n).expand(k, len(edge), n, n)]
    for a in m.unbind(2):
        path.append(path[-1] @ a)
    return torch.stack(path, 2).argmax(-1)


@lru_cache(None)
def kernels(n):
    # Fixed spatial quadrature around nominal arms. No true centers at inference.
    grid = torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2)).float()
    d = (
        GRID - arms(n)[:, :, None, None, None, :] - grid[:, None, None, :]
    ) / torch.tensor([1.32, 0.86])
    w = (-0.5 * d.square().sum(-1)).exp().flatten(-2)
    return w / w.square().sum(-1, keepdim=True), grid


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv1d(11, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 3, 1),
        )
        self.pair = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, y, n):
        b = len(y)
        w, grid = kernels(n)
        a = torch.view_as_complex(
            torch.einsum(
                "btpc,tnop->btnoc", torch.view_as_real(y.flatten(-2)), w
            ).contiguous()
        )
        base = arms(n).expand(b, -1, -1, -1)
        h = torch.cat([a.abs(), base / 4.4], -1).transpose(1, 2).reshape(b * n, T, -1)
        v = (
            self.local(h.transpose(1, 2))
            .transpose(1, 2)
            .reshape(b, n, T, 3)
            .transpose(1, 2)
        )
        shift = v[..., :2]
        weights = (-2 * (grid - shift[..., None, :]).square().sum(-1)).softmax(-1)
        z = (a * weights).sum(-1).reshape(b, STAGES, L, n).transpose(-1, -2)
        left = z[:, :-1, :, -4:].flip(-1)
        right = z[:, 1:, :, :4]
        cross = left[:, :, :, None, :, None].conj() * right[:, :, None, :, None, :]
        features = torch.cat([cross.real, cross.imag, cross.abs()], -1).flatten(-2)
        return self.pair(features).squeeze(-1), base + shift, v[..., 2]


def fit(pool):
    torch.manual_seed(610)
    net = Bridge()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sets = {n: scenes(pool, n, 480, 610 + n) for n in (2, 3, 4)}
    curve = []
    for epoch in range(12):
        losslog = []
        for _ in range(15):
            for n, data in sets.items():
                i = torch.randint(480, (32,))
                y, x, vis, ids = [v[i] for v in data]
                e, mu, h = net(y, n)
                ll, m = distribution(e)
                loss = (ll.logsumexp(-1) - (target(ids) * e).sum((-1, -2))).mean() / n
                loss = (
                    loss
                    + F.mse_loss(mu, x)
                    + 0.4
                    * F.binary_cross_entropy_with_logits(
                        h, vis.float(), pos_weight=None
                    )
                )
                loss = (
                    loss
                    + 0.4
                    * ((compose(m) - target(ids[:, [0, -1]])[:, 0]) ** 2).sum(-1).mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
                losslog.append(loss.item())
        curve.append(float(np.mean(losslog)))
        print(epoch, curve[-1], flush=True)
    return net.eval(), curve


@torch.no_grad()
def evaluate(net, data, mode):
    y, x, vis, ids = data
    if mode == "Rotated":
        g = torch.Generator().manual_seed(61000)
        y = y * torch.exp(2j * torch.pi * torch.rand((len(y), T, 1, 1), generator=g))
    e, mu, h = net(y, ids.shape[-1])
    if mode == "Uniform":
        e.zero_()
    _, m = distribution(e)
    end = compose(m)
    truth = target(ids[:, [0, -1]])[:, 0]
    distance = (mu - x).square().sum(-1)
    hidden = ~vis
    first = (m.argmax(-1) == target(ids).argmax(-1)).float()
    return dict(
        local=first.mean((1, 2)).tolist(),
        final=(end.argmax(-1) == truth.argmax(-1)).float().mean(1).tolist(),
        brier=(end - truth).square().sum(2).mean(1).tolist(),
        visible=float(distance[vis].mean().sqrt()),
        hidden=float(distance[hidden].mean().sqrt()) if hidden.any() else None,
        visibility_brier=float((h.sigmoid() - vis.float()).square().mean()),
        mean_confidence=float(end.max(2).values.mean()),
    )


def run(folder):
    torch.set_num_threads(1)
    pools = {m: track(np.load(folder / f"iq{m}.npy")) for m in (10, 11, 12)}
    net, curve = fit(pools[10])
    rows = []
    for n in range(2, 7):
        for mouse in (11, 12):
            for gaps in (True, False, "all"):
                data = scenes(pools[mouse], n, 128, 1000 * mouse + n, gaps)
                row = dict(n=n, mouse=mouse, gaps=gaps)
                for k in ("IQ", "Rotated", "Uniform"):
                    row[k] = evaluate(net, data, k)
                rows.append(row)
    (OUT / "set_iq_bridge.json").write_text(
        json.dumps(dict(rows=rows, loss=curve), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    ns = range(2, 7)
    for title, key, gap, color in [
        ("IQ, no gaps", "IQ", False, "#3f79ac"),
        ("IQ, one gap", "IQ", True, "#00836c"),
        ("IQ, all absent", "IQ", "all", "#92518d"),
        ("Rotated, gaps", "Rotated", True, "#c4793d"),
        ("Uniform", "Uniform", True, "#77808a"),
    ]:
        for a, k in zip(ax, ["local", "final", "brier"]):
            vals = [
                np.mean([r[key][k] for r in rows if r["n"] == n and r["gaps"] == gap])
                for n in ns
            ]
            print(title, k, np.round(vals, 4))
            a.plot(ns, vals, "o-", label=title, color=color)
    for a, t in zip(
        ax,
        ["One encounter · top-1", "Three encounters · top-1", "Final identity Brier"],
    ):
        a.set(title=t, xticks=list(ns), xlabel="Bubbles", ylim=(0, 1.08))
        a.axvspan(4.5, 6.1, color=".93", zorder=-1)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "set_iq_bridge.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
