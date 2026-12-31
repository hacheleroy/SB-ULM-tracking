"""Controlled wide-field ULMShare injections and finite path proposals."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import expit
from .latent_revisions import movie
from .paired_paths import decoder, TEST, acquire, OUT, draw
from .path_decoder import velocities, predict

L = 8
M = 8


def inject(tiles, psf, n, index, rng, width):
    # Reassemble a contiguous 2x2 tile field. The prefix used for preprocessing
    # and the injection windows do not overlap.
    i, j = divmod(index % 16, 4)
    f = tiles.reshape(8, 8, 96, 25, 25)[2 * i : 2 * i + 2, 2 * j : 2 * j + 2, 48::4]
    f = f.transpose(2, 0, 3, 1, 4).reshape(12, 50, 50).copy()
    angle = rng.uniform(0, 2 * np.pi, n)
    speed = rng.uniform(0.7, 1.15, (n, 1))
    vel = speed * np.c_[np.sin(angle), np.cos(angle)]
    centre = 24.5 + rng.uniform(-width / 2, width / 2, (n, 2))
    xy = centre + (np.arange(12)[:, None, None] - 6) * vel
    xy += np.cumsum(rng.normal(0, 0.10, xy.shape), axis=0)
    phase = rng.uniform(-np.pi, np.pi, n) + np.arange(12)[:, None] * rng.uniform(
        -0.8, 0.8, n
    )
    phase += np.cumsum(rng.normal(0, 0.18, (12, n)), 0)
    bright = np.ones((12, n), bool)
    for h in range(1, 12):
        bright[h] = rng.random(n) < np.where(bright[h - 1], 0.86, 0.5)
    amp = rng.uniform(8, 14, n) * np.exp(1j * phase) * np.where(bright, 1, 0.23)
    board = np.pad(f, ((0, 0), (5, 5), (5, 5)))
    for h in range(12):
        for a in range(n):
            z, x = xy[h, a].astype(int)
            dz, dx = xy[h, a] - [z, x]
            for u, v in np.ndindex(2, 2):
                board[h, z + 1 + u : z + 10 + u, x + 1 + v : x + 10 + v] += (
                    amp[h, a] * psf * abs(1 - u - dz) * abs(1 - v - dx)
                )
    f = board[:, 5:-5, 5:-5]
    # Known noisy enrollment at snapshot 3. No future labels enter decoding.
    seeds = xy[3] + rng.normal(0, 0.28, (n, 2))
    peaks = (maximum_filter(abs(f), (1, 3, 3)) == abs(f)) & (abs(f) > 4)
    obs = [(np.argwhere(m), im[m]) for m, im in zip(peaks, f)]
    dist = cdist(xy[-1], obs[-1][0])
    r, c = linear_sum_assignment(np.where(dist <= 1.35, dist, 1e3))
    ok = dist[r, c] <= 1.35
    target = np.zeros(n, int)
    target[r[ok]] = c[ok] + 1
    seed_iq = f[3][tuple(np.rint(seeds).astype(int).T)]
    return seeds, seed_iq, obs, target


def decode(net, seeds, iq, obs):
    t = np.arange(12) - 3
    centre = (
        seeds[:, None, None, :]
        + velocities()[None, :, None, :] * t[None, None, :, None]
    )
    inputs = []
    supports = []
    for h, (pts, amps) in enumerate(obs):
        dist = cdist(centre[:, :, h].reshape(-1, 2), pts).reshape(
            len(seeds), 33, len(pts)
        )
        if len(pts):
            k = dist.argmin(-1)
            delta = dist.min(-1)
            value = amps[k]
        else:
            delta = np.full((len(seeds), 33), 100.0)
            value = np.ones_like(delta)
        s = np.exp(-(delta**2) / 2)
        ph = np.angle(value * iq[:, None].conj())
        inputs.append(
            np.stack(
                [
                    delta.clip(0, 3),
                    s,
                    np.full_like(delta, t[h] / 12),
                    s * np.log(abs(value)).clip(0, 4),
                    s * np.cos(ph),
                    s * np.sin(ph),
                ],
                -1,
            )
        )
        if h > 3:
            supports.append(dist)
    w, b = predict(net, 6, np.stack(inputs, 2).astype("f"))
    return w.astype(float), expit(b[:, :, 4:]).astype(float), supports


def local(dist, hit, h):
    # Model definition: at most 3 closest peaks within 2.5 px. All other
    # Gaussian probability becomes a miss, including empty frames.
    den = np.exp(-0.5 * (dist / (0.61 + 0.06 * (h + 1))) ** 2)
    den /= np.maximum(den.sum(-1, keepdims=True), 1e-30)
    ids = np.argsort(dist, axis=-1)[..., :3]
    kept = np.take_along_axis(den, ids, -1) * (np.take_along_axis(dist, ids, -1) <= 2.5)
    return ids + 1, kept * hit[..., None], hit * (1 - kept.sum(-1))


def bank(law, rng, m=M):
    w, hit, supports = law
    n = len(w)
    v = draw(rng.random((n, m - 1)), w[:, None, :])
    paths = np.zeros((n, m, L), np.int32)
    removed = []
    for h, dist in enumerate(supports):
        ids, a, lost = local(dist, hit[:, :, h], h)
        removed.append((lost * w).sum() / n)
        i = np.arange(n)[:, None]
        b = a[i, v]
        p = np.concatenate([(1 - b.sum(-1, keepdims=True)).clip(min=0), b], -1)
        k = draw(rng.random((n, m - 1)), p)
        choices = np.concatenate([np.zeros((*v.shape, 1), int), ids[i, v]], -1)
        paths[:, 1:, h] = np.take_along_axis(choices, k[..., None], -1)[..., 0]
    return paths, float(np.mean(removed))


def conflicts(paths):
    n, m, t = paths.shape
    blocks = np.zeros((n, m, n), np.uint16)
    for h in range(t):
        z = paths[:, :, h]
        a, b = np.where(z > 0)
        vals = z[a, b]
        r, c = np.where((vals[:, None] == vals) & (a[:, None] != a))
        np.bitwise_or.at(blocks, (a[r], b[r], a[c]), (1 << b[c]).astype(np.uint16))
    return blocks


def order(blocks):
    # Greedily minimize the count of active constraints across the cut.
    n, m, _ = blocks.shape
    adj = blocks.any(1)
    left = np.ones(n, bool)
    active = np.zeros(n, bool)
    result = []
    for _ in range(n):
        cost = (left & (active | adj)).sum(1) - active.astype(int)
        j = np.argmin(np.where(left, cost * (n + 1) + (adj & left).sum(1), 1e6))
        result.append(j)
        active |= adj[j]
        left[j] = False
    return np.asarray(result)


def samples(root, ids, count):
    torch.set_num_threads(1)
    net = decoder()
    for k in ids:
        tiles, psf = movie(root, k)
        for n in [16, 32]:
            for u in range(count):
                width = [30, 21][u % 2]
                rng = np.random.default_rng(1350000 + k * 1000 + n * 20 + u)
                seeds, iq, obs, y = inject(tiles, psf, n, u, rng, width)
                law = decode(net, seeds, iq, obs)
                p, removed = bank(law, rng)
                blocks = conflicts(p)
                perm = order(blocks)
                yield dict(
                    k=k,
                    n=n,
                    u=u,
                    width=width,
                    removed=removed,
                    permutation=perm.tolist(),
                    peaks=np.mean([len(a) for a, b in obs[4:]]),
                ), p[perm], y[perm], law, seeds[perm]
