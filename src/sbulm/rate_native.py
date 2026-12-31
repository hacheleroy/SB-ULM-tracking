"""One-step prediction on untouched native IQ using the frozen motion laws."""

from pathlib import Path
import sys, json, tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter, map_coordinates
import torch
from . import rate_prior as rp
from .rate_study import geometric
from .rate_sampler import sample, build, bind
from .crowd_fit import models, correct
from .retention_law import OUT


def peaks(f):
    mask = (abs(f) > 4) & (abs(f) == maximum_filter(abs(f), (1, 3, 3)))
    return [(np.argwhere(m), z[m]) for m, z in zip(mask, f)]


def frame_score(target, xy, w):
    pts = peaks(target[None])[0][0]
    d = cKDTree(pts).query(xy)[0]
    strength = map_coordinates(np.log1p(abs(target)), xy.transpose(2, 0, 1), order=1)
    return dict(
        near=float((w * (d <= 1.35)).sum()), intensity=float((w * strength).sum())
    )


def native(args):
    root, k, so = args
    torch.set_num_threads(1)
    fn = bind(so)
    net = rp.load(1)
    gate = rp.restore(rp.prior(), "rate_prior")
    theta = models()["joint"]
    tiles, _ = rp.movie(root, k)
    rows = []
    for u in range(16):
        i, j = divmod(u, 4)
        block = tiles.reshape(8, 8, 96, 25, 25)[
            2 * i : 2 * i + 2, 2 * j : 2 * j + 2, 48:85:3
        ]
        x = block.transpose(2, 0, 3, 1, 4).reshape(13, 50, 50)
        f = x[:12]
        obs = peaks(f)
        seeds = obs[3][0]
        seeds = seeds[((seeds >= 11) & (seeds <= 38)).all(1)]
        if not len(seeds):
            continue
        data = rp.features(net, seeds, f, obs)
        p = rp.predict(gate, data)
        laws = geometric(data, p)
        del laws["fixed"]
        laws["joint"] = correct(data, p, theta)
        seed = 14200000 + 1000 * k + u * 2
        rng = np.random.default_rng(seed)
        order = np.arange(12)
        order[order != 3] = rng.permutation(order[order != 3])
        shuffled = rp.features(net, seeds, f[order], [obs[h] for h in order])
        laws["shuffled"] = correct(shuffled, rp.predict(gate, shuffled), theta)
        w = {
            name: np.mean([sample(fn, law, seed + h, velocity=True) for h in (0, 1)], 0)
            for name, law in laws.items()
        }
        xy = seeds[:, None] + rp.arcs(9)
        # No held-out field enters inference or enrollment.
        score = {key: frame_score(x[12], xy, v) for key, v in w.items()}
        score["stationary"] = frame_score(
            x[12], seeds[:, None], np.ones((len(seeds), 1))
        )
        rows.append(dict(k=k, u=u, n=len(seeds), scores=score))
    print(k, len(rows), sum(x["n"] for x in rows), flush=True)
    return rows


def main(root):
    with tempfile.TemporaryDirectory() as tmp:
        so = build(tmp)
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows = sum(pool.map(native, [(root, k, so) for k in rp.TEST]), [])
    (OUT / "rate_native.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rp.acquire(root)
    main(root)
