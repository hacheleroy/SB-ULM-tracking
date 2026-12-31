"""Anchored eight-step paths with a shared velocity, lifetime and phase slope."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .paired_paths import scenes, candidates, acquire, OUT

L = 8
MODES = ["independent", "survival", "joint"]


def data(batch):
    arrays = []
    offset = 0
    for t, xy, iq, label, live, _ in batch:
        a = np.flatnonzero(t < 4)
        if len(a) == 0:
            offset += 4
            continue
        f, d, slots = candidates((t, xy, iq), a)
        step = t[a, None] + np.arange(1, L + 1)
        ix = np.arange(len(a))[:, None]
        x = f.transpose(0, 2, 1, 3)[ix, step].transpose(0, 2, 1, 3)
        den = d.transpose(0, 2, 1, 3)[ix, step].transpose(0, 2, 1, 3)
        b = slots[step]
        phase = np.angle(iq[b] * iq[a, None, None].conj())
        tag = label[a, None]
        correct = (tag[..., None] >= 0) & (b >= 0) & (label[b] == tag[..., None])
        y = (correct * np.arange(1, 13)).sum(-1)
        last = ((tag >= 0) & live[step, tag]).sum(1)
        # A clutter seed has no continuing reference. No tag enters x,d,phase.
        arrays.append((x, den, phase, y, last, t[a] + offset, np.log(abs(iq[a]))))
        offset += 4
    return [
        torch.as_tensor(
            np.concatenate(z), dtype=torch.long if i in [3, 4, 5] else torch.float32
        )
        for i, z in enumerate(zip(*arrays))
    ]


class Law(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(
            nn.Linear((6 if mode == "joint" else 4) * L + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 3 * L + 3),
        )

    def forward(self, x, den, phase, mag):
        feats = x if self.mode == "joint" else x[..., :4]
        z = self.net(
            torch.cat(
                [feats.flatten(2), mag[:, None, None].expand(-1, x.shape[1], 1)], -1
            )
        )
        v = z[..., 0].log_softmax(-1)
        # Class d permits d future live frames. Last bin includes censoring.
        life = z[..., 1 : L + 2].log_softmax(-1)
        if self.mode == "independent":
            life = torch.full_like(life, -torch.inf)
            life[..., -1] = 0
        hit = z[..., L + 2 : 2 * L + 2]
        if self.mode == "joint":
            omega = z[..., -1].tanh()
            concentration = 4 * z[..., 2 * L + 2 : -1].sigmoid()
            rot = omega[..., None] * torch.arange(1, L + 1)
            den = den * torch.exp(
                concentration[..., None] * torch.cos(phase[:, None] - rot[..., None])
            )
        hit = hit.sigmoid()[..., None]
        linked = hit * den / den.sum(-1, keepdim=True).clamp_min(1e-12)
        return (
            v,
            life,
            torch.cat([(1 - linked.sum(-1, keepdim=True)).clamp_min(0), linked], -1),
        )


def loss(net, batch):
    x, d, phase, y, last, _, mag = batch
    v, life, p = net(x, d, phase, mag)
    if net.mode == "independent":
        last = torch.full_like(last, L)
    ll = (
        p.gather(-1, y[:, None, :, None].expand(-1, v.shape[1], -1, 1))
        .squeeze(-1)
        .clamp_min(1e-15)
        .log()
    )
    live = torch.arange(L) < last[:, None]
    path = life.gather(-1, last[:, None, None].expand(-1, v.shape[1], 1)).squeeze(
        -1
    ) + (ll * live[:, None]).sum(-1)
    return -(v + path).logsumexp(-1).mean()


def train(root):
    torch.set_num_threads(1)
    batch = data(scenes(root, 10, 128) + scenes(root, 11, 128))
    dev = data(scenes(root, 12, 128))
    print("anchors", len(batch[0]), len(dev[0]), flush=True)
    result = {}
    for mode in MODES:
        torch.manual_seed(130)
        net = Law(mode)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        curve = []
        for i in range(16):
            for j in torch.randperm(len(batch[0])).split(128):
                obj = loss(net, [a[j] for a in batch])
                opt.zero_grad()
                obj.backward()
                opt.step()
            with torch.no_grad():
                score = sum(
                    loss(net, [a[j] for a in dev]).item() * len(j)
                    for j in torch.arange(len(dev[0])).split(128)
                ) / len(dev[0])
            if not curve or score < min(curve):
                result[mode] = dict(
                    epoch=i + 1,
                    weights={k: v.tolist() for k, v in net.state_dict().items()},
                )
            curve.append(score)
            print(mode, i + 1, score, flush=True)
        result[mode]["validation"] = curve
    (OUT / "lifetime_weights.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    train(root)
