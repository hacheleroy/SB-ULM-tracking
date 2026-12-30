"""Compare the complex innovations along competing gap trajectories."""

import json
import numpy as np
from . import fragment_movies as fm
from .bridge_transfer import OUT


def predictor(prefix):
    # Two-sided conditional prediction in the complex image domain.
    v = prefix[:, ::3, ::3].astype(complex)
    x = np.stack([v[:-2].ravel(), v[2:].ravel()], 1)
    y = v[1:-1].ravel()
    w = np.linalg.solve(x.conj().T @ x + len(x) * 0.05 * np.eye(2), x.conj().T @ y)
    return w


def features(movie, g, w):
    # Subtract fitted visible sources first. Compare complex matched
    # responses on the interpolant to two flanking paths on each axis.
    r = movie.residual
    innov = r[1:-1] - w[0] * r[:-2] - w[1] * r[2:]
    i, j, h = g["i"], g["j"], g["h"]
    e, t = np.where(np.arange(1, 8)[None, :] < h[:, None])
    t = t + 1
    p = movie.pos
    u = t / h[e]
    pos = p[i[e], 2] * (1 - u[:, None]) + p[j[e], 0] * u[:, None]
    time = movie.start[i[e]] + 2 + t
    # Bilinear interpolation of matched-filter maps avoids rasterizing a
    # separate PSF for every location in every candidate.
    offsets = np.array([[0, 0], [-2, 0], [2, 0], [0, -2], [0, 2]])
    a = pos[:, None, :] + offsets
    x, z = np.moveaxis(a, -1, 0)

    def read(field):
        grid = np.zeros((len(field), 25, 25), complex)
        grid[:, 7:18, 7:18] = field.reshape(-1, 11, 11)
        matched = np.fft.ifft2(
            np.fft.fft2(grid) * np.fft.fft2(movie.psf).conj()
        ) / np.sum(abs(movie.psf) ** 2)
        b, d = np.floor(x).astype(int), np.floor(z).astype(int)
        v = x - b
        y = z - d
        return sum(
            alpha * beta * matched[time[:, None] - 1, 12 + b + k, 12 + d + l]
            for k, alpha in enumerate([1 - v, v])
            for l, beta in enumerate([1 - y, y])
        )

    raw = read(r[1:-1])
    new = read(innov)
    c = movie.coef
    left = c[i[e], 2]
    right = c[j[e], 0]
    proj = 0.5 * (fm.unit(left) + fm.unit(right))
    columns = []
    for response in (new, raw):
        centre = response[:, 0]
        side = response[:, 1:].mean(1)
        diff = centre - side
        noise = np.sqrt((abs(response[:, 1:]) ** 2).mean(1) + 0.05)
        a1 = (centre * fm.unit(left).conj()).real
        a2 = (centre * fm.unit(right).conj()).real
        aligned = diff * proj.conj()
        columns.extend(
            [
                abs(centre),
                abs(centre) / noise,
                abs(diff),
                a1,
                a2,
                np.minimum(a1, a2),
                aligned.real,
                aligned.real / noise,
                abs(aligned.imag),
                (centre * proj.conj()).real,
            ]
        )
    X = np.column_stack(columns).clip(-15, 15)
    groups = np.zeros((len(h), X.shape[1]))
    np.add.at(groups, e, X)
    return groups / (h - 1)[:, None]


def data(root, code, modes):
    iq = fm.nd.iq
    field = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    phase = {
        k: np.array(v)
        for k, v in json.loads((OUT / "gap_transfer.json").read_text())["native"][
            "weights"
        ].items()
    }
    fields, psf = fm.backgrounds((field[48:], iq.jb.hb.donors(field[:48])["psf"]))
    pool = fm.phase_pool(root, code)
    w = predictor(field[:48])
    for mode in modes:
        rows = []
        for k in ((3, 4, 6, 8, 9, 10) if code < 12 else (4, 8)):
            for idx, b in enumerate(fields):
                seed = 10200000 + 10000 * code + 100 * k + idx
                frac = {"quarter": 0.25, "half": 0.5, "three": 0.75}.get(mode)
                if frac is not None:
                    seed += int(1e6 * frac)
                movie, y = fm.simulate(
                    b, psf, pool, k, seed, "faint" if frac is not None else mode, frac
                )
                g = fm.graph(movie, phase)
                g.update(pos=movie.pos, coef=movie.coef, variance=movie.variance)
                g["acoustic"] = features(movie, g, w)
                rows.append((g, y, k))
        yield mode, rows


def link_features(g, kind):
    from .utility_cover import features

    motion, iq = features(g)
    # Remove the old residual amplitude and midpoint phase features from
    # the endpoint baseline. Keep measured endpoint phase and magnitude.
    b = motion.shape[1]
    endpoint = np.delete(iq, [b + 3, b + 5, b + 9], axis=1)
    if kind == "endpoint":
        return endpoint
    v = g["acoustic"]
    if kind == "raw":
        v = v[:, 10:]
    if kind == "innovation":
        v = v[:, :10]
    if kind == "shuffled":
        # Apply the same permutation within each gap duration to all cues.
        v = v.copy()
        rng = np.random.default_rng(113 + len(v))
        for lag in np.unique(g["h"]):
            mask = g["h"] == lag
            v[mask] = rng.permutation(v[mask])
    return np.column_stack([endpoint, v])


def learn(samples, kind):
    # Conditional contrast across all feasible competing heads, and
    # symmetrically across all tails. A zero-logit stop competes on both sides.
    import torch
    from .cover_process import Expert

    torch.manual_seed(113)
    rng = np.random.default_rng(113)
    data = []
    for g, y, k in samples:
        z = torch.tensor(link_features(g, kind), dtype=torch.float32)
        data.append((z, g["i"], g["j"], y["next"][g["i"]] == g["j"], len(g["start"])))
    x = torch.cat([d[0] for d in data])
    net = Expert(x.shape[1])
    net.mean.copy_(x.mean(0))
    net.sd.copy_(x.std(0).clamp_min(0.03))
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.04)
    for epoch in range(26):
        for idx in np.array_split(rng.permutation(len(data)), 32):
            X, i, j, y, n = zip(*(data[t] for t in idx))
            off = np.cumsum([0, *n[:-1]])
            s = net(torch.cat(X))
            hit = np.concatenate(y)
            loss = -s[hit].sum()
            for ends in [i, j]:
                z = torch.tensor(np.concatenate([e + o for e, o in zip(ends, off)]))
                loss = (
                    loss + 0.5 * torch.ones(sum(n)).index_add(0, z, s.exp()).log().sum()
                )
            opt.zero_grad()
            (loss / sum(n)).backward()
            opt.step()
    return net.eval()


def score(net, g, kind):
    import torch

    with torch.no_grad():
        return (
            net(torch.tensor(link_features(g, kind), dtype=torch.float32))
            .double()
            .numpy()
        )
