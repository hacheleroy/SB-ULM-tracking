"""Exact two-anchor path bridge and a corrected full-path sampler."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from .path_decoder import candidates, predict, model, TEST, scenes, acquire, T
from .retention_law import read, OUT


def decoder():
    m = model(6)
    m.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in read("path_decoder")["models"]["6"]["weights"].items()
        }
    )
    return m.eval()


def singles(net, obs):
    t = obs[0]
    x, d, slots = candidates(obs, np.flatnonzero(t < 4))
    w, b = predict(net, 6, x)
    # Frozen zero-offset version. Empty frames are forced misses.
    p = d.astype(float) * expit(b[..., None])
    p /= np.maximum(1, p.sum(-1, keepdims=True))
    return w.astype(float), np.concatenate([1 - p.sum(-1, keepdims=True), p], -1), slots


def competing(t, w, p):
    single = np.einsum("av,avtj->atj", w, p[..., 1:])
    best = None
    for f in range(4):
        a = np.where(t == f)[0]
        if len(a) < 2:
            continue
        x = single[a, f + 1 :].reshape(len(a), -1)
        risk = np.triu(x @ x.T, 1)
        i, j = np.unravel_index(risk.argmax(), risk.shape)
        if i == j:
            j = 1
        if best is None or risk[i, j] > best[0]:
            best = (risk[i, j], a[[i, j]], f)
    return best


def kernels(w, p, pin=None):
    # pin = (relative time, class of first anchor, class of second anchor)
    a, b = p
    norm = 1 - np.einsum("itk,jtk->ijt", a[..., 1:], b[..., 1:])
    if pin is not None:
        t, i, j = pin
        if i == j and i > 0:
            raise ValueError("incompatible endpoints")
        norm[..., t] = np.outer(a[:, t, i], b[:, t, j])
    weight = np.outer(*w) * norm.prod(-1)
    if weight.sum() <= 0:
        raise ValueError("empty bridge")
    return weight / weight.sum()


def conditional(a, b):
    # Marginal over valid pairs. Class zero may be shared.
    avoid = 1 - b
    avoid[..., 0] = 1
    z = a * avoid
    return z / z.sum(-1, keepdims=True)


def exact(w, p, h, pin=None):
    q = kernels(w, p, pin)
    if pin is not None and h == pin[0]:
        return np.eye(p.shape[-1])[list(pin[1:])]
    a, b = p[0, :, h][:, None, :], p[1, :, h][None, :, :]
    return np.stack(
        [
            np.einsum("ij,ijk->k", q, row)
            for row in [conditional(a, b), conditional(b, a)]
        ]
    )


def draw(u, p):
    return (
        (u[..., None] >= np.cumsum(p / p.sum(-1, keepdims=True), axis=-1))
        .sum(-1)
        .clip(max=p.shape[-1] - 1)
    )


def bridge(w, p, n, rng, pin=None):
    z = kernels(w, p, pin)
    i, j = np.unravel_index(rng.choice(z.size, n, p=z.ravel()), z.shape)
    a, b = p[0, i], p[1, j]
    x = draw(rng.random(a.shape[:-1]), conditional(a, b))
    allowed = (x[..., None] == 0) | (x[..., None] != np.arange(p.shape[-1]))
    y = draw(rng.random(x.shape), b * allowed)
    if pin is not None:
        h, s, t = pin
        x[:, h], y[:, h] = s, t
    return np.stack([x, y], 1), i, j


def moments(paths, k, h):
    return np.stack([np.bincount(u, minlength=k) / len(u) for u in paths[:, :, h].T])


def experiment(w, p, rng, h=7):
    # Independent lines and slots, then drop a random loser on collision.
    # This repair changes the law. The exact sampler conditions before drawing.
    n = 256
    a, b = [p[j, draw(rng.random(n), w[j])] for j in range(2)]
    x, y = [draw(rng.random(a.shape[:-1]), v) for v in [a, b]]
    dup = (x == y) & (x > 0)
    who = rng.random(x.shape) < 0.5
    x[dup & who] = 0
    y[dup & ~who] = 0
    raw = np.stack([x, y], 1)
    corrected, i, j = bridge(w, p, n, rng)
    ca, cb = p[0, i, h], p[1, j, h]
    rb = np.stack([conditional(ca, cb), conditional(cb, ca)], 1)
    ref = exact(w, p, h)

    def error(u):
        return np.sum((u - ref) ** 2) / 2

    return [
        [error(moments(s[:m], p.shape[-1], h)) for s in [raw, corrected]]
        + [error(rb[:m].mean(0))]
        for m in [8, 32, 128, 256]
    ]


def run(root):
    torch.set_num_threads(1)
    net = decoder()
    rng = np.random.default_rng(129)
    rows = {}
    for k in TEST:
        vals = []
        for t, xy, iq, *_ in scenes(root, k, 64):
            w, p, _ = singles(net, (t, xy, iq))
            best = competing(t, w, p)
            if best is None:
                continue
            risk, ids, f = best
            vals.append([float(risk), experiment(w[ids], p[ids, :, f + 1 :], rng)])
        rows[k] = dict(
            count=len(vals),
            mean_conflicts=float(np.mean([v[0] for v in vals])),
            mse=np.mean([v[1] for v in vals], 0).tolist(),
        )
        print(k, rows[k], flush=True)
    (OUT / "paired_paths.json").write_text(
        json.dumps(
            dict(
                draws=[8, 32, 128, 256],
                methods=["repair", "bridge", "integrated"],
                movies=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
