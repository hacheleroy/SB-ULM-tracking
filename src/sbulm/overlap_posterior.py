"""Joint position and association inference from coherent, overlapping IQ images."""

from pathlib import Path
import json, sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .coherent_paths import phase_series, track, OUT

T = 12
TIME = torch.arange(T) - 5.5
GRID = torch.stack(
    torch.meshgrid(torch.arange(16) - 7.5, torch.arange(16) - 7.5, indexing="xy"), -1
)


def render(x, z, width):
    # Coherent field addition before envelope detection.
    d = (GRID - x[..., None, None, :]) / width
    return ((-0.5 * d.square().sum(-1)).exp() * z[..., None, None]).sum(2)


def scenes(pool, n, seed, shift=False):
    rng = np.random.default_rng(seed)
    u = TIME.numpy()[None, :, None]
    center = (
        rng.uniform(-1.35, 1.35, (n, 1, 2)) + rng.uniform(-0.135, 0.135, (n, 1, 2)) * u
    )
    sep = rng.uniform(0.49, 0.81, (n, 1, 1)) * abs(u)
    axis = rng.uniform(-0.48, 0.48, (n, 1, 1))
    delta = np.concatenate([sep, axis * sep], 2)
    x = torch.Tensor(np.stack([center - delta, center + delta], 2))
    swap = torch.Tensor(rng.permutation(np.arange(n) % 2))
    phase = phase_series(pool, T, 2 * n, rng).T.reshape(n, 2, T).transpose(0, 2, 1)
    z = torch.tensor(np.exp(1j * phase), dtype=torch.cfloat)
    z[swap.bool(), 6:] = z[swap.bool(), 6:].flip(2)
    wid = torch.Tensor([1.7, 1.08] if shift else [1.32, 0.86])
    chunks = []
    for a, b in zip(x.split(128), z.split(128)):
        y = render(a, b, wid)
        noise = torch.tensor(rng.normal(size=(*y.shape, 2)), dtype=torch.float32)
        chunks.append(y + torch.view_as_complex(noise) * (0.26 if shift else 0.16))
    return torch.cat(chunks), x, swap


def phase_links(y, x):
    # Sample both soft spots, using predicted positions only. Compare the
    # complex left-minus-right fields before and after the ambiguous interval.
    d = (GRID - x[..., None, None, :]) / x.new_tensor([1.32, 0.86])
    w = (-0.5 * d.square().sum(-1)).exp()
    diff = (y * (w[:, :, 0] - w[:, :, 1])).sum((-1, -2))
    a = diff[:, :6].flip(1)
    b = diff[:, 6:]
    cross = a[:, :, None].conj() * b[:, None, :] / 16
    return torch.view_as_real(cross).flatten(1)


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(65, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU()
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(48, 64, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 64, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 8, 1),
        )
        self.link = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, y):
        if y.shape[1:] != (12, 16, 16):
            raise ValueError("expected twelve 16x16 frames")
        s = F.avg_pool2d(y.abs(), 2).flatten(2)
        h = self.encode(torch.cat([s, (TIME / 6).expand(len(y), -1)[..., None]], -1))
        v = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        mean = v[..., :4].view(len(y), T, 2, 2)
        sd = 0.025 + F.softplus(v[..., 4:].view_as(mean))
        logit = self.link(phase_links(y, mean)).flatten()
        return mean, sd, logit


def fit(data, envelope):
    torch.manual_seed(6001)
    net = Joint()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    y, x, swap = data
    if envelope:
        y = y.abs().to(torch.cfloat)
    curve = []
    for epoch in range(14):
        losses = []
        for i in torch.randperm(len(y)).split(96):
            mu, sd, l = net(y[i])
            loss = F.binary_cross_entropy_with_logits(l, swap[i])
            if epoch < 3:
                loss = loss + ((mu - x[i]) ** 2).mean()
            else:
                loss = loss + (sd.log() + 0.5 * ((mu - x[i]) / sd).square()).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
        print(envelope, epoch, curve[-1], flush=True)
    return net.eval(), curve


def ordered(x, swap):
    return torch.cat(
        [
            x[:, :6],
            torch.where(swap[:, None, None, None].bool(), x[:, 6:].flip(2), x[:, 6:]),
        ],
        1,
    )


def draw(pred, k):
    mu, sd, logit = pred
    xx = mu + sd * torch.randn((k, *mu.shape))
    labels = torch.bernoulli(logit.sigmoid().expand(k, -1))
    return ordered(xx.flatten(0, 1), labels.flatten()).view_as(xx)


@torch.no_grad()
def evaluate(net, data, mode):
    y, x, truth = data
    if mode == "Envelope":
        y = y.abs().to(torch.cfloat)
    if mode == "Scrambled":
        g = torch.Generator().manual_seed(606)
        y = y * torch.exp(2j * torch.pi * torch.rand((*y.shape[:2], 1, 1), generator=g))
    mu, sd, logit = net(y)
    p = logit.sigmoid()
    err = (mu - x).square().sum(-1)
    end = (ordered(mu, p > 0.5)[:, -1] - ordered(x, truth)[:, -1]).square().sum(-1)
    rows = dict(
        brier=float((p - truth).square().mean()),
        accuracy=float(((p > 0.5) == truth.bool()).float().mean()),
        overlap=float(err[:, 5:7].mean().sqrt()),
        endpoint=float(end.mean().sqrt()),
        cover=float(((mu - x).abs() <= 1.28155157 * sd).float().mean()),
        prob=p.tolist(),
        labels=truth.tolist(),
    )
    return rows, mu


def plot(out, example):
    y, x, mu = example
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
    for a, j in zip(ax[0], [1, 5, 10]):
        a.imshow(abs(y[j]), cmap="gray", extent=(-8, 8, 8, -8))
        for z, mark, c in [(x, "+", "#ffd463"), (mu, "o", "#45e1d3")]:
            a.plot(*z[j].T, mark, mfc="none", mec=c, mew=1.6, ms=9)
        a.set(title=f"Frame {j+1}", xticks=[], yticks=[])
    for a, key, title in zip(
        ax[1],
        ["accuracy", "brier", "endpoint"],
        ["Association accuracy", "Binary Brier", "Endpoint RMSE (pixels)"],
    ):
        for j, (tag, c) in enumerate(
            zip(["Envelope", "IQ", "Scrambled"], ["#8699ad", "#00796b", "#b46e3b"])
        ):
            vals = [
                np.mean([r[tag][key] for r in out["rows"] if r["shift"] == shift])
                for shift in (False, True)
            ]
            a.bar(np.arange(2) + 0.26 * (j - 1), vals, 0.25, label=tag, color=c)
        a.set(xticks=[0, 1], xticklabels=["Matched", "Wider PSF"], title=title)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "overlap_posterior.png", dpi=165)


def run(folder):
    torch.set_num_threads(1)
    pools = {m: track(np.load(folder / f"iq{m}.npy")) for m in (10, 11, 12)}
    train = scenes(pools[10], 3072, 6000)
    nets = {}
    out = dict(rows=[], losses={})
    for tag in ["IQ", "Envelope"]:
        nets[tag], out["losses"][tag] = fit(train, tag == "Envelope")
    for m in [11, 12]:
        for shift in [False, True]:
            d = scenes(pools[m], 512, 6010 + m, shift)
            row = dict(source=m, shift=shift)
            for tag in ["IQ", "Envelope", "Scrambled"]:
                row[tag], mu = evaluate(nets.get(tag, nets["IQ"]), d, tag)
                if tag == "IQ" and not shift and m == 11:
                    example = (d[0][0], d[1][0], mu[0])
                print(m, shift, tag, list(row[tag].values())[:5], flush=True)
            out["rows"].append(row)
    (OUT / "overlap_posterior.json").write_text(json.dumps(out, allow_nan=False))
    plot(out, example)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
