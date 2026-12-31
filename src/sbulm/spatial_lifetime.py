"""Exploratory cross-fitted lifetime recalibration on disjoint fields of view."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from .prefix_lifetime import (
    parse,
    tilt,
    fit,
    Law,
    TEST,
    read,
    OUT,
    movie,
    scene,
    data,
    scenes,
    acquire,
    simulate,
    stats,
)


def run(root):
    torch.set_num_threads(1)
    weights = read("lifetime_weights")
    result = {}
    for k in TEST:
        tiles, psf = movie(root, k)
        rng = np.random.default_rng(132000 + k)
        local = data([scene(tiles, psf, rng, i) for i in range(64)])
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
            train = parse(net, local)
            prior, p, g, y, last = parse(net, test)
            offsets = []
            for half in [0, 1]:
                # 8x8 non-overlapping image patches, four origins per patch.
                ref = train[2] // 128 != half
                b = fit([z[ref] for z in train])
                selected = g // 128 == half
                prior[selected] = tilt(prior[selected], b)
                offsets.append(b)
            prob, alive, _, _ = simulate(prior, p, g, 130000 + k)
            row[mode] = dict(offsets=offsets, exclusive=stats(prob, alive, y, last))
        result[k] = row
        print(
            k,
            [
                (mode, r["offsets"], r["exclusive"]["brier"][-1])
                for mode, r in row.items()
            ],
            flush=True,
        )
    (OUT / "spatial_lifetime.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
