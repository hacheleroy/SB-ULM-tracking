"""Frozen transfer to ULTRA-SR magnitude movies and native ULMShare IQ."""

from pathlib import Path
import json, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.optimize import linear_sum_assignment
from . import rate_prior as rp, ultra_sr as us
from .rate_sampler import sample, build, bind
from .rate_study import geometric, score
from .crowd_fit import correct, models
from .retention_law import read, OUT


@torch.no_grad()
def magnitude(net, frames, peaks, grid, r, threshold, scale):
    # Units of half the matching radius. Use the detector's depth standardization.
    obs = [((a[:, :2] - grid[0]) / (0.5 * r), 4 * a[:, 2] / threshold) for a in peaks]
    seeds = obs[3][0]
    x = []
    ids = []
    sp = []
    for h, (im, (pts, amps)) in enumerate(zip(frames, obs, strict=True)):
        pos = seeds[:, None] + rp.arcs(h - 3)
        d, j = cKDTree(pts).query(pos, k=3)
        nearest = d[:, :, 0]
        s = np.exp(-(nearest**2) / 2)
        value = np.r_[amps, 0][j[:, :, 0]]
        y = gaussian_filter(
            im.astype(float), np.maximum(0.65, r * scale / grid[1][::-1])
        )
        mu = gaussian_filter(y.mean(1), 10)
        sd = np.sqrt(np.maximum(gaussian_filter((y * y).mean(1), 10) - mu**2, 1))
        amp = 4 * np.maximum(0, (y - mu[:, None]) / sd[:, None]) / threshold
        z = map_coordinates(
            amp, (pos * (0.5 * r / grid[1])).transpose(2, 0, 1)[::-1], order=1
        )
        zero = np.zeros_like(z)
        x.extend(
            [
                nearest.clip(0, 3),
                s,
                s * np.log1p(abs(value)),
                zero,
                zero,
                np.log1p(z),
                zero,
                zero,
            ]
        )
        if h >= 4:
            a = np.exp(-0.5 * (d / (0.61 + 0.06 * (h - 3))) ** 2)
            a /= np.maximum(a.sum(-1, keepdims=True), 1e-30)
            ids.append(np.where(j < len(pts), j + 1, 0))
            sp.append(a * (d <= 2.5))
    a = net(torch.from_numpy(np.stack(x, -1).astype("f"))).numpy().astype(float)
    return a, np.stack(ids, 2), np.stack(sp, 2), (cdist(seeds, seeds) < 5).sum(1) - 1


def decoded(q):
    # Bayes rule for class accuracy with private misses.
    n = len(q)
    rows, cols = linear_sum_assignment(
        np.column_stack([q[:, 1:], np.repeat(q[:, :1], n, 1)]), maximize=True
    )
    return np.where(cols < q.shape[1] - 1, cols + 1, 0)


def nearest(a, b, r):
    d = cdist(a[:, :2], b[:, :2])
    i, j = linear_sum_assignment(np.column_stack([d, np.full((len(a), len(a)), 4 * r)]))
    return np.where(j < len(b), j + 1, 0)


def evaluate_movie(args):
    root, k, so = args
    torch.set_num_threads(1)
    fn = bind(so)
    decoder = rp.load(1)
    gate = rp.restore(rp.prior(), "rate_prior")
    theta = models()["joint"]
    cfg = read("ultra_sr")[f"simu{k}"]["detector"]
    frames, truth, grid, r = us.load(root / "challenge_data" / f"simu{k}")
    np.testing.assert_allclose(r, cfg["r"])
    results = []
    for start in range(0, len(frames) - 11, 12):
        movie = frames[start : start + 12]
        peaks = us.filter_peaks(
            list(us.detect(movie, grid, r, cfg["scale"])), cfg["threshold"]
        )
        data = magnitude(decoder, movie, peaks, grid, r, cfg["threshold"], cfg["scale"])
        p = rp.predict(gate, data)
        laws = geometric(data, p)
        laws.pop("fixed")
        laws["joint"] = correct(data, p, theta)
        seed = 1420000 + 10000 * k + 2 * start
        pred = {}
        for name, law in laws.items():
            a, b = [sample(fn, law, seed + j) for j in [0, 1]]
            pred[name] = (a + b) / 2
        nn = nearest(peaks[3], peaks[11], r)
        # Only now use reference IDs. All anchors enter the denominator.
        src = us.match(peaks[3], truth[start + 3], r)[0]
        dst = us.match(peaks[11], truth[start + 11], r)[0]
        i, j = us.links(src, dst)
        y = np.zeros(len(src), int)
        y[i] = j + 1
        metrics = {
            name: dict(
                **score(q, y),
                links=int((decoded(q) > 0).sum()),
                correct=int(((decoded(q) == y) & (y > 0)).sum()),
            )
            for name, q in pred.items()
        }
        metrics["nearest"] = dict(
            links=int((nn > 0).sum()), correct=int(((nn == y) & (y > 0)).sum())
        )
        results.append(dict(k=k, start=start, n=len(src), true=len(i), scores=metrics))
        if start % 60 == 0:
            print(k, start, len(src), len(i), flush=True)
    return results


def main(root):
    with tempfile.TemporaryDirectory() as tmp:
        so = build(tmp)
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = sum(pool.map(evaluate_movie, [(root, k, so) for k in [1, 2]]), [])
    (OUT / "rate_ultra.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
