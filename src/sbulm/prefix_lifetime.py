"""Exploratory lifetime calibration with independent injections on a recording prefix."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from .exclusive_lifetime import (
    data,
    simulate,
    stats,
    Law,
    acquire,
    TEST,
    OUT,
    read,
    scenes,
)
from .latent_revisions import movie, scene


def prefix(root, k):
    tiles, psf = movie(root, k)
    history = np.concatenate([tiles[:, :48]] * 2, axis=1)
    rng = np.random.default_rng(131000 + k)
    return data([scene(history, psf, rng, i) for i in range(64)])


@torch.no_grad()
def parse(net, batch):
    x, d, phase, y, last, g, mag = batch
    v, life, p = net(x, d, phase, mag)
    return (
        (v[..., None] + life).exp().numpy(),
        p.numpy(),
        g.numpy(),
        y.numpy(),
        last.numpy(),
    )


def tilt(prior, b):
    w = prior.copy()
    w[:, :, 0] *= np.exp(b)
    return w / w.sum((1, 2), keepdims=True)


def fit(z):
    # Minimize the average multiclass Brier over all eight future times
    # for the free anchor law. Only the no-live-future atom is modified.
    prior, p, _, y, _ = z
    alive = prior[..., 1:][..., ::-1].cumsum(-1)[..., ::-1]
    masses = np.einsum("bvt,bvtk->btk", alive, p[..., 1:])
    p0 = prior[:, :, 0].sum(1)
    target = np.eye(13)[y]

    def risk(b):
        linked = masses / (1 + np.expm1(b) * p0[:, None, None])
        return np.mean(
            (target[..., 0] - 1 + linked.sum(-1)) ** 2
            + ((target[..., 1:] - linked) ** 2).sum(-1)
        )

    return float(minimize_scalar(risk, bounds=(-8, 8), method="bounded").x)


def run(root):
    torch.set_num_threads(1)
    weights = read("lifetime_weights")
    result = {}
    for k in TEST:
        train = prefix(root, k)
        test = data(scenes(root, k, 64))
        row = {}
        for mode in ["survival", "joint"]:
            net = Law(mode)
            net.load_state_dict(
                {
                    key: torch.tensor(value)
                    for key, value in weights[mode]["weights"].items()
                }
            )
            b = fit(parse(net, train))
            prior, p, g, y, last = parse(net, test)
            prob, alive, _, _ = simulate(tilt(prior, b), p, g, 130000 + k)
            row[mode] = dict(offset=b, exclusive=stats(prob, alive, y, last))
        result[k] = row
        print(
            k,
            [
                (mode, r["offset"], r["exclusive"]["brier"][-1])
                for mode, r in row.items()
            ],
            flush=True,
        )
    (OUT / "prefix_lifetime.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
