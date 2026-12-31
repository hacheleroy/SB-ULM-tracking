"""Evaluate the existing physical stitcher on the same ULTRA-SR windows."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .rate_prior import arcs
from . import long_returns as lr
from .retention_law import read, OUT


def stitch(peaks, r, prior):
    off = np.cumsum([0] + list(map(len, peaks)))
    inputs = lr.gaps(peaks, off, prior["gate"], r)
    path = lr.stitch(
        *inputs, (np.asarray(prior["stitch_weights"]), prior["stitch_cut"])
    )
    idx = np.arange(off[3], off[4])
    for _ in range(8):
        valid = (idx >= 0) & (idx < off[11])
        idx[valid] = path[idx[valid]]
    return np.where(idx >= off[11], idx - off[11] + 1, 0)


def main(root):
    out = []
    for k in [1, 2]:
        cfg = read("ultra_sr")[f"simu{k}"]["detector"]
        prior = read("bridge_transfer")["long"][str(k)]
        frames, truth, grid, r = lr.u.load(root / "challenge_data" / f"simu{k}")
        for row in read("rate_ultra"):
            if row["k"] != k:
                continue
            t = row["start"]
            peaks = lr.u.filter_peaks(
                list(lr.u.detect(frames[t : t + 12], grid, r, cfg["scale"])),
                cfg["threshold"],
            )
            dest = stitch(peaks, r, prior)
            a, b = [lr.u.match(peaks[j], truth[t + j], r)[0] for j in (3, 11)]
            i, j = lr.u.links(a, b)
            assert len(i) == row["true"] and len(a) == row["n"]
            # Diagnostic only. Rebuild the exact terminal candidate list.
            origin = peaks[3][i, :2] / (0.5 * r)
            delta = peaks[11][:, :2] / (0.5 * r)
            d, ix = cKDTree(delta).query(origin[:, None] + arcs(8), k=3)
            available = ((ix == j[:, None, None]) & (d <= 2.5)).any(axis=(1, 2))
            same = dest[i] == j + 1
            extra = dict(
                covered=int(available.sum()), physical_in=int((available & same).sum())
            )
            out.append(
                dict(
                    **extra,
                    k=k,
                    start=t,
                    links=int((dest > 0).sum()),
                    correct=int((dest[i] == j + 1).sum()),
                )
            )
    (OUT / "rate_physical.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
