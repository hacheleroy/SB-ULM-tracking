"""Observable whole-track candidates with physical prefixes and suffixes."""

from pathlib import Path
import sys
import numpy as np


def descriptors(row, i, path, physical):
    # All entries of path are global peak indices, -1 denotes no observation.
    # Use the track's pre-anchor history for the velocity at enrollment.
    points = row["points"]
    f = row["f"][i]
    n = len(i)
    loc = np.arange(n)
    full = np.column_stack([f[:, :4], path])
    prev = np.full(n, -1)
    last = np.zeros(n, int)
    v = np.zeros((n, 2))
    length = np.zeros(n)
    measures = np.zeros((n, 8))
    strength = np.zeros(n)
    for t, k in enumerate(full.T):
        ok = k >= 0
        a = points[k]
        dt = t - last
        delta = (a[:, :2] - points[prev, :2]) / np.maximum(dt, 1)[:, None]
        if t > 3:
            dv = np.linalg.norm(delta - v, axis=1) * (length > 1)
            speed = np.linalg.norm(delta, axis=1)
            da = abs(points[prev, 3] - a[:, 3])
            vals = np.stack([dv, dv, speed, speed, dt - 1, dt - 1, da, da], 1)
            measures[ok, ::2] += vals[ok, ::2]
            measures[ok, 1::2] = np.maximum(measures[ok, 1::2], vals[ok, 1::2])
            strength[ok] += a[ok, 2]
        v[ok] = delta[ok] * (prev[ok, None] >= 0)
        prev[ok] = k[ok]
        last[ok] = t
        length[ok] += 1
    nobs = (path >= 0).sum(1)
    first = points[f[:, 3]]
    end = points[prev]
    length = np.maximum(nobs, 1)
    measures[:, ::2] /= length[:, None]
    has = path[:, -1] >= 0
    p = f[:, 11] >= 0
    same = (path == f[:, 4:]) & (path >= 0)
    owned = np.isin(path[:, -1], row["f"][:, 11]) & has
    return np.column_stack(
        [
            has,
            physical,
            p,
            owned,
            nobs / 8,
            same.sum(1) / 8,
            (f[:, :3] >= 0).sum(1) / 3,
            (f[:, 4:] >= 0).sum(1) / 8,
            np.log1p(first[:, 2]),
            first[:, 3],
            np.log1p(end[:, 2]),
            end[:, 3],
            np.log1p(strength / length),
            np.log1p(np.linalg.norm(first[:, :2] - end[:, :2], axis=1)),
            abs(first[:, 3] - end[:, 3]),
            np.log1p(measures),
        ]
    ).astype("f")


def bank(row):
    f, b, off = row["f"], row["b"], row["off"]
    i, j = row["i"], row["j"]
    n = len(f)
    # One group per endpoint, including a private stop. Conditional on a
    # positive endpoint, draw one of eight cut times or a direct gap.
    cuts = np.arange(3, 11)
    a = np.where(np.arange(4, 12) > cuts[:, None], b[j, None, 4:], f[i, None, 4:])
    gap = np.full((len(i), 1, 8), -1)
    gap[:, :, -1] = b[j, None, 11]
    a = np.concatenate([a, gap], 1).reshape(-1, 8)
    miss = f[:, 4:].copy()
    miss[:, -1] = -1
    paths = np.vstack([np.full_like(miss, -1), miss, a])
    group = np.r_[np.arange(n), np.arange(n), n + np.arange(len(i)).repeat(9)]
    source = np.r_[np.arange(n), i]
    ordered = np.argsort(source[group], kind="stable")
    paths = paths[ordered]
    group = group[ordered]
    owner = source[group]
    same = np.r_[np.zeros(n, bool), row["physical"]][group]
    x = descriptors(row, owner, paths, same)
    ptr = np.r_[0, np.cumsum(np.bincount(owner, minlength=n))]
    assert np.all(paths[ptr[:-1]] == -1)
    # Keep labels out of the feature cache construction.
    return dict(
        x=x,
        paths=(paths + 1).astype("i"),
        ptr=ptr.astype("i"),
        group=group.astype("i"),
        src=source.astype("i"),
        dest=np.r_[np.full(n, -1), j].astype("i"),
        physical=np.r_[np.zeros(n, bool), row["physical"]],
        off=off,
    )


def supervise(bank, y):
    # Only called for source training or after constructing the test bank.
    target = np.where(y >= 0, y + bank["off"][4:12] + 1, 0)
    middle = bank["paths"][:, :7] == target[bank["src"][bank["group"]], :7]
    return middle, bank["dest"] == y[bank["src"], -1]


def prepare(cache):
    for k in (1, 2):
        for t in range(0, 489, 12):
            with np.load(cache / f"{k}_{t}.npz") as r:
                obj = bank(dict(r))
                np.savez(cache / f"b{k}_{t}.npz", **obj, y=r["y"])
        print(k, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
