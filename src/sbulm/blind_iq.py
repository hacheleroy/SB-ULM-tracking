"""Estimate count, path coordinates and identity transitions from complex frames."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .set_iq_bridge import phase_series, render, track, OUT, target, compose


def movies(pool, n, b, seed, shift=False, equal=False):
    rng = np.random.default_rng(seed)
    t = np.arange(32)
    center = rng.uniform(-1, 1, (b, 1, 1, 2)) + np.linspace(-1, 1, 32)[
        None, :, None, None
    ] * rng.uniform(-0.6, 0.6, (b, 1, 1, 2))
    theta = (
        rng.uniform(0, 2 * np.pi, (b, 4, 1))
        + np.arange(n) * 2 * np.pi / n
        + rng.normal(0, 0.085, (b, 4, n))
    )
    angle = theta.repeat(8, 1) + np.tile(np.linspace(-1, 1, 8), 4)[
        None, :, None
    ] * rng.uniform(-0.35, 0.35, (b, 1, n))
    radius = np.sin((t % 8 + 0.5) * np.pi / 8)
    radius[:4] = radius[-4:] = radius[3]
    scale = rng.uniform(3.9, 5.25, (b, 4, n)).repeat(8, 1) * radius[None, :, None]
    x = torch.Tensor(
        center + scale[..., None] * np.stack([np.cos(angle), np.sin(angle)], -1)
    )
    ids = torch.tensor(
        np.array([[rng.permutation(n) for _ in range(4)] for _ in range(b)])
    )
    phase = phase_series(pool, 32, b * n, rng).T.reshape(b, n, 32).transpose(0, 2, 1)
    amp = rng.uniform(0.8, 1.2, (b, 1, n))
    if equal:
        amp = np.ones_like(amp)
    z = torch.tensor(amp * np.exp(1j * phase), dtype=torch.cfloat)
    for k in (8, 16, 24):
        j = rng.integers(n, size=b)
        r = rng.integers(1, 4, size=b)
        z[torch.arange(b), :, j] *= torch.tensor(abs(t[None, :] - k + 0.5) > r[:, None])
    z = z.gather(2, ids.repeat_interleave(8, 1))
    w = torch.Tensor([1.62, 1.06] if shift else [1.32, 0.86])
    y = torch.cat([render(a, d, w) for a, d in zip(x.split(24), z.split(24))])
    return (
        y + 0.16 * torch.view_as_complex(torch.Tensor(rng.normal(size=(*y.shape, 2)))),
        x.reshape(b, 4, 8, n, 2).transpose(2, 3),
        ids,
    )


def peaks(y):
    a = y.abs().reshape(-1, 4, 8, 16, 16)
    h = a[:, :, 3:5].mean(2)
    f = h * (F.max_pool2d(h, 3, 1, 1) == h)
    heights, j = f.flatten(2).topk(8)
    centers = torch.stack([j % 16, j // 16], -1) - 7.5
    return heights, centers


def sinkhorn(e, steps=22):
    # Balance positive affinities. Add the residual mass by a rank-one repair.
    p = e.clamp(-6, 6).exp()
    for _ in range(steps):
        p = p / p.sum(-1, keepdim=True)
        p = p / p.sum(-2, keepdim=True)
    p = p / p.sum(-1, keepdim=True).clamp_min(1.0)
    p = p / p.sum(-2, keepdim=True).clamp_min(1.0)
    a = (1 - p.sum(-1, keepdim=True)).clamp_min(0)
    b = (1 - p.sum(-2, keepdim=True)).clamp_min(0)
    return p + a * b / a.sum(-2, keepdim=True).clamp_min(1e-8)


def decompose(p):
    # A polynomial-size Birkhoff decomposition to numerical precision.
    r = np.array(p, dtype=float, copy=True)
    n = len(r)
    weights, orders = [], []
    for _ in range(n * n):
        i, j = linear_sum_assignment(-np.log(r.clip(1e-30)))
        w = r[i, j].min()
        if w <= 0:
            break
        r[i, j] -= w
        weights.append(w)
        orders.append(j)
    if abs(sum(weights) - 1) > 2.0e-5:
        raise ValueError("unbalanced transport")
    return np.array(weights) / sum(weights), np.array(orders)


def sample(m, k, rng):
    # Conditional on the inferred count. Preserve bijections at every encounter.
    paths = [np.tile(np.arange(m.shape[-1]), (k, 1))]
    for p in m:
        w, orders = decompose(p)
        draw = orders[rng.choice(len(w), k, p=w)]
        paths.append(np.take_along_axis(draw, paths[-1], 1))
    return np.stack(paths, 1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.count = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 5))
        self.path = nn.Sequential(
            nn.Linear(8 * 81 + 2, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
        )
        self.link = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 1))

    def localize(self, y, c):
        b, s, n, _ = c.shape
        idx = (c + 7.5).long()
        a = y.abs().reshape(b * s, 8, 16, 16)
        p = (
            F.pad(a, (4, 4, 4, 4))
            .unfold(2, 9, 1)
            .unfold(3, 9, 1)
            .permute(0, 2, 3, 1, 4, 5)
        )
        v = p[torch.arange(b * s).view(b, s, 1), idx[..., 1], idx[..., 0]].flatten(3)
        return c[..., None, :] + self.path(torch.cat([v, c / 5], -1)).reshape(
            b, s, n, 8, 2
        )

    def associate(self, y, x):
        b, s, n = x.shape[:3]
        grid = x.transpose(2, 3).reshape(-1, n, 1, 2) / 7.5
        a = torch.view_as_real(y).reshape(-1, 16, 16, 2).permute(0, 3, 1, 2)
        z = F.grid_sample(a, grid, align_corners=True).reshape(b, s, 8, 2, n)
        z = torch.complex(z[:, :, :, 0], z[:, :, :, 1]).transpose(2, 3)
        v = z[:, :-1, :, None, -4:, None].conj() * z[:, 1:, None, :, None, :4]
        f = torch.cat([v.real, v.imag, v.abs()], -1).flatten(-2)
        return sinkhorn(self.link(f).squeeze(-1))

    def forward(self, y):
        h, c = peaks(y)
        post = self.count(h.flatten(1)).softmax(-1)
        result = []
        for i, k in enumerate(post.argmax(-1) + 2):
            x = self.localize(y[i : i + 1], c[i : i + 1, :, :k])
            result.append((x[0], self.associate(y[i : i + 1], x)[0]))
        return post, result


def train(pool):
    torch.manual_seed(62)
    net = Model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    data = {n: movies(pool, n, 320, 6200 + n) for n in range(2, 7)}
    losslog = []
    for epoch in range(16):
        log = []
        for _ in range(10):
            for n in torch.randperm(5).add(2).tolist():
                j = torch.randint(320, (32,))
                y, x, ids = [a[j] for a in data[n]]
                h, c = peaks(y)
                # Training only. Match peaks to the annotated tracks, never reorder test inputs.
                d = torch.cdist(c[:, :, :n], x[:, :, :, 3:5].mean(3))
                order = torch.tensor(
                    np.stack(
                        [linear_sum_assignment(a)[1] for a in d.flatten(0, 1).numpy()]
                    )
                ).view(32, 4, n)
                truth = x.gather(2, order[..., None, None].expand_as(x))
                links = target(ids.gather(2, order))
                pred = net.localize(y, c[:, :, :n])
                m = net.associate(y, pred)
                loss = F.cross_entropy(
                    net.count(h.flatten(1)), torch.full((32,), n - 2)
                )
                loss = loss + F.smooth_l1_loss(pred, truth)
                loss = (
                    loss
                    - (links * m.clamp_min(1e-7).log()).sum(-1).mean()
                    + 0.3 * (compose(m) - compose(links)).square().sum(-1).mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
                log.append(loss.item())
        losslog.append(float(np.mean(log)))
        print(epoch, losslog[-1], flush=True)
    return net.eval(), losslog


def align(pred, truth):
    # Assign tracks by trajectory distance solely for scoring.
    d = (pred[:, :, None] - truth[:, None]).square().sum(-1).mean(-1).sqrt()
    match = torch.full(pred.shape[:2], -1, dtype=torch.long)
    err = []
    for h, cost in enumerate(d):
        i, j = linear_sum_assignment(cost.numpy())
        keep = cost[i, j].numpy() <= 1.5
        match[h, i[keep]] = torch.tensor(j[keep])
        err.extend(cost[i, j][keep].tolist())
    return match, err


def score(x, m, truth, ids):
    match, d = align(x, truth)
    ii = ids.gather(1, match.clamp_min(0))
    ii[match < 0] = -1
    end = compose(m[None])[0]
    _, decision = linear_sum_assignment(-end.numpy())
    ok = (ii[0] >= 0) & (ii[0] == ii[-1, decision])
    n = ids.shape[1]
    correct = int(ok.sum())
    # One false negative per missed identity, one false positive per unmatched prediction.
    return dict(
        correct=correct,
        recall=correct / n,
        f1=2 * correct / (n + len(end)),
        matched=len(d),
        mse=float(np.sum(np.square(d))),
        max_defect=float(abs(m.sum(-1) - 1).max()),
    )


@torch.no_grad()
def evaluate(net, pools, curve):
    rows = []
    g = torch.Generator().manual_seed(627)
    for n in range(2, 7):
        for mouse in (11, 12):
            for shift in (False, True, "equal"):
                equal = shift == "equal"
                y, x, ids = movies(
                    pools[mouse], n, 64, 100 * mouse + n, shift is True, equal
                )
                prob, paths = net(y)
                rotated = y * torch.exp(
                    2j * torch.pi * torch.rand((len(y), 32, 1, 1), generator=g)
                )
                oracle = net.associate(y, x)
                for i, (p, m) in enumerate(paths):
                    rot = net.associate(rotated[i : i + 1], p[None])[0]
                    r = dict(
                        n=n,
                        source=mouse,
                        shift=shift,
                        count=len(m[0]),
                        confidence=prob[i].max().item(),
                        count_nll=float(-prob[i, n - 2].log()),
                        **score(p, m, x[i], ids[i]),
                    )
                    r["rotated"] = score(p, rot, x[i], ids[i])["f1"]
                    r["oracle"] = score(x[i], oracle[i], x[i], ids[i])["f1"]
                    # Exercise the actual generative sampler on each inferred sequence.
                    sample(m.numpy(), 4, np.random.default_rng(i))
                    rows.append(r)
    (OUT / "blind_iq.json").write_text(
        json.dumps(dict(rows=rows, loss=curve), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for s, col in zip([False, True, "equal"], ["#007964", "#b96139", "#9d477f"]):
        line = []
        for n in range(2, 7):
            r = [a for a in rows if a["n"] == n and a["shift"] == s]
            mean = lambda key: np.mean([a[key] for a in r])
            line.append(
                [
                    np.mean([a["count"] == n for a in r]),
                    mean("f1"),
                    mean("rotated"),
                    mean("oracle"),
                    mean("recall"),
                    mean("matched") / (4 * n),
                    np.sqrt(mean("mse") / mean("matched")),
                ]
            )
        v = np.array(line)
        print(s, np.round(v, 4), v.mean(0), flush=True)
        for a, k in zip(ax, [0, 5, 1]):
            a.plot(
                range(2, 7),
                v[:, k],
                "o-",
                color=col,
                label=(
                    "Equal strength"
                    if s == "equal"
                    else ("Wider PSF" if s else "Matched")
                ),
            )
        if not s:
            ax[2].plot(
                range(2, 7), v[:, 2], "s--", color="#777777", label="Rotated, matched"
            )
            ax[2].plot(
                range(2, 7),
                v[:, 3],
                "d--",
                color="#505eaa",
                label="True paths, matched",
            )
    for a, t in zip(
        ax, ["Count accuracy", "Tracklet recall within 1.5 px", "Final identity F1"]
    ):
        a.set(
            xticks=range(2, 7), xlabel="True number of bubbles", title=t, ylim=(0, 1.05)
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "blind_iq.png", dpi=150)


def run(folder):
    torch.set_num_threads(1)
    pools = {m: track(np.load(folder / f"iq{m}.npy")) for m in (10, 11, 12)}
    net, curve = train(pools[10])
    evaluate(net, pools, curve)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
