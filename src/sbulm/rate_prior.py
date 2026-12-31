"""Conditional continuous turn-rate density, evaluated by quadrature."""

from pathlib import Path
import sys, json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter, map_coordinates
from scipy.spatial.distance import cdist
from scipy.special import softmax, expit
from .crowded_paths import TEST, OUT, movie, acquire, local
from .expanded_generator import grid, load, offsets
from scipy.special import logsumexp
from .retention_law import read


def inject(tiles, psf, n, index, rng, width, omega):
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
    if np.any(omega):
        dt = np.arange(12)[:, None, None] - 6
        normal = np.c_[vel[:, 1], -vel[:, 0]]
        z = dt * omega[:, None]
        xy = centre + dt * (
            np.sinc(z / np.pi) * vel + 0.5 * z * np.sinc(z / (2 * np.pi)) ** 2 * normal
        )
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
    truth = np.zeros((n, 8), int)
    for h, (pts, _) in enumerate(obs[4:]):
        d = cdist(xy[h + 4], pts)
        r, c = linear_sum_assignment(np.where(d <= 1.35, d, 1e3))
        good = d[r, c] <= 1.35
        truth[r[good], h] = 1 + c[good]
    return seeds, f, obs, truth


# Piecewise-linear density in radians/snapshot plus a point mass at zero.
RATES = np.linspace(-0.21, 0.21, 7)
STEP = 0.07
M = 33
BASE = np.array([0.5, 1, 1, 1, 1, 1, 0.5])


def templates(dt):
    v = grid(16)
    return np.vstack(
        [
            (
                offsets(v, dt, abs(r))[33:97].reshape(2, 32, 2)[int(r < 0)]
                if abs(r) > 1e-9
                else dt * v[1:]
            )
            for r in RATES
        ]
    ).reshape(7, 32, 2)


def arcs(dt):
    return np.concatenate([np.zeros((7, 1, 2)), templates(dt)], axis=1).reshape(-1, 2)


def encode(seeds, f, obs):
    # Local complex samples along each velocity tube. Products cancel
    # a common phase. All snapshots are observed at inference.
    iq = f[3][tuple(np.rint(seeds).astype(int).T)]
    x = []
    dist = []
    last = iq[:, None]
    for h, (pts, amps) in enumerate(obs):
        pos = seeds[:, None] + arcs(h - 3)
        d = cdist(pos.reshape(-1, 2), pts).reshape(len(seeds), pos.shape[1], len(pts))
        if h >= 4:
            dist.append(d)
        z = map_coordinates(f[h], pos.transpose(2, 0, 1), order=1)
        if len(pts):
            near = d.min(-1)
            value = amps[d.argmin(-1)]
        else:
            near = np.full(z.shape, 100.0)
            value = np.zeros_like(z)
        s = np.exp(-(near**2) / 2)
        cross = value * iq[:, None].conj()
        phase = np.angle(cross)
        reliability = s * (abs(cross) > 0)
        corr = z * last.conj()
        corr = corr / (20 + abs(corr))
        x.extend(
            [
                near.clip(0, 3),
                s,
                s * np.log1p(abs(value)),
                reliability * np.cos(phase),
                reliability * np.sin(phase),
                np.log1p(abs(z)),
                corr.real,
                corr.imag,
            ]
        )
        last = z
    return np.stack(x, -1).astype("f"), dist


def scenes(root, ids, count, test=False):
    net = load(1)
    for k in ids:
        tiles, psf = movie(root, k)
        for n in [32, 48]:
            for u in range(count):
                # Draw modes per seed independently of every image random draw.
                code = 14000000 + 10000 * k + 100 * n + u
                rates = np.random.default_rng(code + 1000000)
                mix = rates.uniform(-0.2, 0.2, n) * (rates.random(n) > 0.5)
                for kind, omega in (
                    [
                        ("line", np.zeros(n)),
                        ("turn", np.where(np.arange(n) % 2, 0.16, -0.16)),
                        ("mixed", mix),
                    ]
                    if test
                    else [("mixed", mix)]
                ):
                    tile = u + 8 if test else u
                    seeds, f, obs, y = inject(
                        tiles, psf, n, tile, np.random.default_rng(code), 21, omega
                    )
                    yield dict(k=k, n=n, u=u, kind=kind, tile=tile), omega, y, features(
                        net, seeds, f, obs
                    )


@torch.no_grad()
def features(net, seeds, f, obs):
    x, ds = encode(seeds, f, obs)
    a = net(torch.from_numpy(x)).numpy().astype(float)
    ids = []
    sp = []
    for h, d in enumerate(ds):
        ii, pp, _ = local(d, np.ones(d.shape[:2]), h)
        pad = ((0, 0), (0, 0), (0, 3 - ii.shape[-1]))
        ids.append(np.pad(ii, pad))
        sp.append(np.pad(pp, pad))
    degree = (cdist(seeds, seeds) < 5).sum(1) - 1
    return a, np.stack(ids, 2), np.stack(sp, 2), degree


def describe(data):
    a, _, _, degree = data
    z = a[:, :, 0].reshape(-1, 7, M)
    l = logsumexp(z, -1)
    high = z.max(-1)
    values = [
        l - l.mean(1, keepdims=True),
        high - high.mean(1, keepdims=True),
        high - l,
        l / 10,
    ]
    return np.column_stack([*values, degree / 5]).astype("f")


def prior():
    return torch.nn.Sequential(
        torch.nn.Linear(29, 32), torch.nn.SiLU(), torch.nn.Linear(32, 8)
    )


def density_loss(logits, omega):
    # Component zero is discrete. The remaining components are normalized
    # triangular hats (half area at the two edges).
    x = logits.log_softmax(1)
    grid = torch.as_tensor(RATES, dtype=x.dtype)
    area = torch.as_tensor(STEP * BASE, dtype=x.dtype)
    hats = (1 - abs(omega[:, None] - grid) / STEP).clamp(min=0) / area
    lp = torch.logsumexp(x[:, 1:] + torch.log(hats.clamp(min=1e-30)), 1)
    return -torch.where(omega == 0, x[:, 0], lp).mean()


def nodes(p):
    # Trapezoidal quadrature mass for each normalized hat sits at its peak.
    w = p[:, 1:].copy()
    w[:, 3] += p[:, 0]
    return w


def motion(data, w):
    a, ids, sp, _ = data
    probs = softmax(a[:, :, 0].reshape(-1, 7, M), axis=2)
    return (
        (probs * w[:, :, None]).reshape(len(a), -1),
        ids,
        sp * expit(a[:, :, 1:])[..., None],
    )


def gather(root, ids, count):
    rows = [(describe(data), omega) for _, omega, _, data in scenes(root, ids, count)]
    return [torch.tensor(np.concatenate(x), dtype=torch.float32) for x in zip(*rows)]


def fit(train, dev):
    torch.manual_seed(140)
    net = prior()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    curve = []
    best = np.inf
    x, y = train
    for epoch in range(60):
        for ix in torch.randperm(len(x)).split(128):
            loss = density_loss(net(x[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = density_loss(net(dev[0]), dev[1]).item()
            curve.append(val)
            if val < best:
                best = val
                weights = {k: v.tolist() for k, v in net.state_dict().items()}
    return dict(curve=curve, weights=weights, epoch=int(np.argmin(curve)) + 1)


def restore(net, key):
    net.load_state_dict({k: torch.tensor(v) for k, v in read(key)["weights"].items()})
    return net.eval()


@torch.no_grad()
def predict(net, data):
    return softmax(net(torch.from_numpy(describe(data))).numpy().astype(float), axis=-1)


def main(root):
    torch.set_num_threads(1)
    train = gather(root, [10, 11], 16)
    dev = gather(root, [12], 8)
    result = fit(train, dev)
    result["seeds"] = [len(train[0]), len(dev[0])]
    print(result["epoch"], min(result["curve"]), flush=True)
    (OUT / "rate_prior.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    main(root)
