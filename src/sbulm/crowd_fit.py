"""Exclusion-aware learning using conditional likelihood of entire tracks."""

from pathlib import Path
import json, sys
import torch
import numpy as np
from . import rate_prior as rp
from .retention_law import OUT, read


def inputs(data, p):
    a, ids, sp, degree = data
    w, _, _ = rp.motion(data, rp.nodes(p))
    l = np.log(w.clip(1e-15))
    return l - l.max(1, keepdims=True), a[:, :, 1:], sp.sum(-1), degree[:, None] / 5


def labels(data, y):
    _, ids, sp, _ = data
    # Collision with a different labelled trajectory. This variable only
    # enters the training normalizer. No reference paths enter inference.
    blocked = np.zeros_like(sp, dtype=bool)
    same = ids == y[:, None, :, None]
    for t in range(y.shape[1]):
        blocked[:, :, t] = (
            np.isin(ids[:, :, t], y[:, t]) & (ids[:, :, t] > 0) & ~same[:, :, t]
        )
    return (sp * same).sum(-1), (sp * blocked).sum(-1), (y > 0)


def logits(theta, l, z, s, d):
    # Motion temperature, evidence for visible paths and degree dependence.
    path = (
        (1 + theta[0] + d * theta[1]) * l + theta[2] * z.mean(2) + theta[3] * s.mean(2)
    )
    hit = (
        (1 + theta[4]) * z
        + (theta[5] + theta[6] * d)[:, :, None]
        + theta[7] * l[:, :, None] / 10
    )
    return path, hit.clamp(-14, 14)


def objective(theta, l, z, s, d, target, blocked, visible, conditional):
    path, hit = logits(theta, l, z, s, d)
    hit = hit.sigmoid()
    prob = torch.where(visible[:, None, :], hit * target, 1 - hit * s)
    # Tiny training floor for classes absent from the spatial gate.
    numerator = path + torch.log(prob.clamp(min=1e-9)).sum(2)
    denominator = path
    if conditional:
        denominator = path + torch.log1p(-hit * blocked).sum(2)
    return (denominator.logsumexp(1) - numerator.logsumexp(1)).mean() / 8


def dataset(root, ids, count):
    net = rp.restore(rp.prior(), "rate_prior")
    rows = []
    for meta, omega, y, data in rp.scenes(root, ids, count):
        p = rp.predict(net, data)
        rows.append(
            tuple(
                torch.as_tensor(
                    a, dtype=torch.float32 if a.dtype != bool else torch.bool
                )
                for a in (*inputs(data, p), *labels(data, y))
            )
        )
    return tuple(torch.cat(t) for t in zip(*rows))


def fit(train, dev, conditional):
    torch.manual_seed(141)
    v = torch.zeros(8, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.025)
    curve = []
    best = np.inf
    for epoch in range(14):
        for ix in torch.randperm(len(train[0])).split(160):
            loss = (
                objective(v, *(t[ix] for t in train), conditional)
                + 0.002 * v.square().sum()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = objective(v, *dev, conditional).item()
            curve.append(val)
            if val < best:
                best = val
                params = v.tolist()
    return dict(theta=params, curve=curve, epoch=int(np.argmin(curve)) + 1)


def models():
    return {k: v["theta"] for k, v in read("crowd_fit").items()}


def correct(data, p, theta):
    path, hit = logits(
        torch.as_tensor(theta, dtype=torch.float64),
        *(torch.from_numpy(x) for x in inputs(data, p))
    )
    return path.softmax(1).numpy(), data[1], data[2] * hit.sigmoid().numpy()[..., None]


def main(root):
    torch.set_num_threads(1)
    train = dataset(root, [10, 11], 16)
    dev = dataset(root, [12], 8)
    d = {k: fit(train, dev, k == "joint") for k in ["separate", "joint"]}
    print(d, flush=True)
    (OUT / "crowd_fit.json").write_text(json.dumps(d) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rp.acquire(root)
    main(root)
