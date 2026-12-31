"""Build observable support without identities. Cache locally for repeated fitting."""

from pathlib import Path
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from . import long_returns as lr
from .rate_prior import arcs
from .retention_law import read, OUT


def follow(links, time, start, length):
    path = np.full((len(start), length), -1, dtype=int)
    v = start.copy()
    for j in range(length):
        ii = np.flatnonzero(v >= 0)
        path[ii, time[v[ii]]] = v[ii]
        v[ii] = links[v[ii]]
    return path


def physical(peaks, r, prior):
    off = np.cumsum([0] + list(map(len, peaks)))
    time = np.repeat(np.arange(12), np.diff(off))
    inputs = lr.gaps(peaks, off, prior["gate"], r)
    links = lr.stitch(
        *inputs, (np.asarray(prior["stitch_weights"]), prior["stitch_cut"])
    )
    rev = np.full_like(links, -1)
    keep = np.flatnonzero(links >= 0)
    rev[links[keep]] = keep
    start = np.arange(off[3], off[4])
    prefix = np.maximum(follow(links, time, start, 12), follow(rev, time, start, 12))
    suffix = follow(rev, time, np.arange(off[11], off[12]), 12)
    return prefix, suffix, off


def extrapolate(path, xy, t, end):
    """Two closest available samples on one side, a stationary fallback."""
    axis = np.arange(12)
    order = np.argsort(np.where(path >= 0, abs(axis - t), 99), axis=1)[:, :2]
    a, b = order.T
    u, v = np.take_along_axis(path, order, axis=1).T
    velocity = (xy[u] - xy[v]) / (a - b)[:, None]
    return xy[u] + (end - a)[:, None] * velocity * (v >= 0)[:, None]


def support(peaks, r, prior):
    f, b, off = physical(peaks, r, prior)
    points = np.vstack(peaks).copy()
    points[:, :2] /= r
    xy = points[:, :2]
    src = xy[f[:, 3]]
    dst = xy[b[:, 11]]
    n, m = len(f), len(b)
    old = np.zeros((n, m), bool)
    tree = cKDTree(dst)
    d, j = tree.query(src[:, None] + 0.5 * arcs(8), k=3)
    ok = (d <= 1.25) & (j < m)
    old[np.where(ok)[0], j[ok]] = True
    phys = np.zeros_like(old)
    i = np.flatnonzero(f[:, 11] >= 0)
    phys[i, f[i, 11] - off[11]] = True
    expanded = old | phys
    # Project the last two detections of each truncated physical segment
    # in either direction. Keep only the six closest destinations per end.
    for path, t, end, features, mask in [
        (f, 10, 11, dst, expanded),
        (b, 4, 3, src, expanded.T),
    ]:
        p = path.copy()
        p[:, 11 if end == 11 else slice(0, 4)] = -1
        pred = extrapolate(p, xy, t, end)
        _, ix = cKDTree(features).query(pred, k=6, distance_upper_bound=4.0)
        u, v = np.where(ix < len(features))
        mask[u, ix[u, v]] = True
    ii, jj = np.where(expanded)
    return dict(
        f=f,
        b=b,
        off=off,
        points=points,
        i=ii,
        j=jj,
        old=old[ii, jj],
        physical=phys[ii, jj],
    )


def labels(peaks, truth, r):
    ids = [lr.u.match(a, g, r)[0] for a, g in zip(peaks, truth, strict=True)]
    y = np.full((len(peaks[3]), 8), -1, int)
    for t in range(8):
        i, j = lr.u.links(ids[3], ids[4 + t])
        y[i, t] = j
    return y


def coverage(row):
    i, j = row["i"], row["j"]
    y = row["y"][:, -1]
    match = y[i] == j
    a, p = row["old"], row["physical"]
    return dict(
        n=len(y),
        true=int((y >= 0).sum()),
        old=int((a & match).sum()),
        physical=int((p & match).sum()),
        physical_links=int(p.sum()),
        union=int(((a | p) & match).sum()),
        expanded=int(match.sum()),
        candidates=len(i),
        union_size=int((a | p).sum()),
        old_size=int(a.sum()),
    )


def process(args):
    root, cache, k = args
    cfg = read("ultra_sr")[f"simu{k}"]["detector"]
    prior = read("bridge_transfer")["long"][str(k)]
    frames, truth, grid, r = lr.u.load(root / "challenge_data" / f"simu{k}")
    out = []
    for ref in read("rate_physical"):
        if ref["k"] != k:
            continue
        t = ref["start"]
        peaks = lr.u.filter_peaks(
            list(lr.u.detect(frames[t : t + 12], grid, r, cfg["scale"])),
            cfg["threshold"],
        )
        row = support(peaks, r, prior)
        row["y"] = labels(peaks, truth[t : t + 12], r)
        s = coverage(row)
        assert s["physical"] == ref["correct"] and s["old"] == ref["covered"]
        assert (
            s["physical_links"] == ref["links"]
            and s["union"] == s["old"] + s["physical"] - ref["physical_in"]
        )
        np.savez(cache / f"{k}_{t}.npz", **row)
        out.append(dict(k=k, start=t, **s))
    print(k, {key: sum(r[key] for r in out) for key in s}, flush=True)
    return out


def main(root, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = sum(pool.map(process, [(root, cache, k) for k in (1, 2)]), [])
    (OUT / "hybrid_support.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
