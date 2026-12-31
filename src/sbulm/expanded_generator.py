"""New path law for controlled injections. Frozen baseline from crowded_paths."""

from pathlib import Path
import sys, json
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import maximum_filter, map_coordinates
from scipy.spatial.distance import cdist
from scipy.special import softmax, expit
from .crowded_paths import decode, bank, decoder, TEST, OUT, movie, acquire, local
from .refresh_paths import prepare, simulate
from .retention_law import read


def inject(tiles, psf, n, index, rng, width, turn=0.0):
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
    if turn:
        # Integrate constant angular rate around snapshot 6. Alternating
        # signs do not alter any of the paired random draws below.
        omega = np.where(np.arange(n) % 2, turn, -turn)
        dt = np.arange(12)[:, None, None] - 6
        normal = np.c_[vel[:, 1], -vel[:, 0]]
        xy = (
            centre
            + (
                np.sin(dt * omega[:, None]) * vel
                + (1 - np.cos(dt * omega[:, None])) * normal
            )
            / omega[:, None]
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


def grid(directions):
    a = np.arange(directions) * 2 * np.pi / directions
    uv = np.c_[np.cos(a), np.sin(a)]
    return np.vstack([np.zeros(2), 0.75 * uv, 1.15 * uv])


def offsets(v, dt, bend):
    line = dt * v
    if not bend:
        return line
    # Share the stationary atom. Include straight paths and both turn signs.
    u = v[1:]
    normal = np.c_[u[:, 1], -u[:, 0]]
    along = np.sin(dt * bend) * u / bend
    lateral = (1 - np.cos(dt * bend)) * normal / bend
    return np.vstack([line, along + lateral, along - lateral])


def encode(seeds, f, obs, directions, bend=0.0):
    # Local complex samples along each velocity tube. Products cancel
    # a common phase. All snapshots are observed at inference.
    v = grid(directions)
    iq = f[3][tuple(np.rint(seeds).astype(int).T)]
    x = []
    dist = []
    last = iq[:, None]
    for h, (pts, amps) in enumerate(obs):
        pos = seeds[:, None] + offsets(v, h - 3, bend)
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


def training_row(x, ds, y, omitted):
    # Probability of the labelled spatial class given a hit. A small
    # training floor keeps the objective finite for off-tube trajectories.
    target = []
    for h, d in enumerate(ds):
        ids, p, _ = local(d, np.ones(d.shape[:2]), h)
        target.append((p * (ids == y[:, None, h, None])).sum(-1))
    return (
        x,
        (y > 0).astype("f"),
        np.log(np.stack(target, -1).clip(1e-7)).astype("f"),
        omitted.astype("f"),
    )


def network():
    return torch.nn.Sequential(
        torch.nn.Linear(96, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 9),
    )


def loss(out, det, logp, omitted, extra):
    mixture = out[:, :, 0].log_softmax(1)
    z = out[:, :, 1:]
    l = det[:, None, :] * (z + logp) - torch.nn.functional.softplus(z)
    # Sequence likelihood + terminal marginal likelihood. Optional bonus
    # for training identities absent from the frozen 8-path sample.
    seq = -(mixture + l.sum(-1)).logsumexp(1) / 8
    end = -(mixture + l[:, :, -1]).logsumexp(1)
    return (seq + (1 + extra * omitted) * end).mean()


def scenes(root, ids, count, shift=False):
    net = decoder()
    for k in ids:
        tiles, psf = movie(root, k)
        for n in ([32, 48] if shift else [16, 32]):
            for u in range(count):
                for turn in ([0.0, 0.16] if shift else [0.0]):
                    width = 21 if shift else [30, 21][u % 2]
                    tile = u + 4 if shift else u
                    rng = np.random.default_rng(
                        (1390000 if shift else 1350000) + k * 1000 + n * 20 + u
                    )
                    seeds, f, obs, y = inject(tiles, psf, n, tile, rng, width, turn)
                    iq = f[3][tuple(np.rint(seeds).astype(int).T)]
                    law = decode(net, seeds, iq, obs)
                    paths, _ = bank(law, rng)
                    omitted = (y[:, -1] > 0) & ~(paths[:, :, -1] == y[:, -1, None]).any(
                        -1
                    )
                    meta = dict(n=n, k=k, u=u, width=width, turn=turn, tile=tile)
                    yield meta, seeds, f, obs, y, law, omitted


def dataset(root, ids, count):
    batch = []
    for meta, seeds, f, obs, y, _, omitted in scenes(root, ids, count):
        x, ds = encode(seeds, f, obs, 32)
        batch.append(training_row(x, ds, y, omitted))
    return tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*batch))


def fit(train, dev, extra):
    torch.manual_seed(138)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    x, *y = train
    curve = []
    best = np.inf
    for epoch in range(36):
        net.train()
        for ix in torch.randperm(len(x)).split(128):
            l = loss(net(x[ix]), *(a[ix] for a in y), extra)
            opt.zero_grad()
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = loss(net(dev[0]), *dev[1:], 0.0).item()
            curve.append(val)
            if val < best:
                best = val
                checkpoint = {k: v.tolist() for k, v in net.state_dict().items()}
        if epoch % 6 == 5:
            print(extra, epoch, val, flush=True)
    return dict(
        weights=checkpoint, curve=curve, epoch=int(np.argmin(curve)) + 1, extra=extra
    )


def train_models(root):
    train = dataset(root, [10, 11], 16)
    dev = dataset(root, [12], 8)
    for extra in [0, 1]:
        data = fit(train, dev, extra)
        (OUT / f"expanded_net{extra}.json").write_text(
            json.dumps(data, separators=(",", ":")) + "\n"
        )


def load(extra):
    model = network()
    model.load_state_dict(
        {k: torch.tensor(v) for k, v in read(f"expanded_net{extra}")["weights"].items()}
    )
    return model.eval()


@torch.no_grad()
def predict(net, features):
    x, ds = features
    z = net(torch.from_numpy(x)).numpy().astype(float)
    return prepare((softmax(z[:, :, 0], axis=1), expit(z[:, :, 1:]), ds))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_num_threads(1)
    acquire(root)
    train_models(root)
