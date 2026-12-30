"""Controlled asynchronous fragments with known identities in measured IQ."""

from dataclasses import dataclass
import numpy as np
from . import native_dynamics as nd
from .local_memory import atoms, unit

T = 48
H = 8


@dataclass
class Movie:
    start: np.ndarray
    pos: np.ndarray
    coef: np.ndarray
    variance: np.ndarray
    residual: np.ndarray
    psf: np.ndarray


def backgrounds(prepared):
    data, template = prepared
    # Source phase snippets from the disjoint prefix are supplied separately.
    psf = np.zeros((25, 25), complex)
    psf[:9, :9] = template
    return nd.iq.tf.tiles(data), np.roll(psf, (-4, -4), axis=(0, 1))


def phase_pool(root, code):
    data = nd.iq.tf.split_movie(np.load(root / f"iq{nd.iq.IDS.get(code,code)}.npy"))[
        :48
    ]
    template = nd.iq.jb.hb.donors(data)["psf"]
    return [unit(a[1:] * a[:-1].conj()) for a in nd.chains((data, template))]


def simulate(field, psf, pool, k, seed, mode="faint", short_fraction=None):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    # Sources enter and leave at different times. Their closest approaches
    # have different offsets and directions around the middle of the clip.
    birth = rng.integers(0, 17, k)
    end = rng.integers(30, T, k)
    if mode in ("turnover", "turnover_random"):
        birth = rng.integers(0, 30, k)
        end = np.minimum(T - 1, birth + rng.integers(9, 29, k))
    if short_fraction is not None:
        if not 0 <= short_fraction <= 1:
            raise ValueError("Invalid short-lifetime probability")
        change = rng.random(k) < short_fraction
        later = rng.integers(0, 30, k)
        birth = np.where(change, later, birth)
        end = np.where(change, np.minimum(T - 1, later + rng.integers(9, 29, k)), end)
    v = rng.uniform(-0.18, 0.18, (k, 2))
    origin = rng.normal(0, 1.15, (k, 2))
    u = t[:, None, None] - 23
    pos = origin + v * u + 0.0015 * u**2 * rng.normal(size=(k, 2))
    pos += 0.045 * rng.normal(size=(T, k, 2)).cumsum(0)
    # Keep the simulated centres inside the observed patch.
    pos = 5 * np.tanh(pos / 5)
    fragments = []
    visible = np.zeros((T, k), bool)
    for j in range(k):
        s = birth[j]
        while s + 2 <= end[j]:
            visible[s : s + 3, j] = True
            fragments.append((s, j))
            s += 3 + rng.integers(1, 7)
    # Random tie order and no simulation IDs in the inference object.
    rng.shuffle(fragments)
    start, src = np.array(sorted(fragments, key=lambda x: x[0])).T
    frames = start[:, None] + np.arange(3)
    loc = pos[frames, src[:, None]] + rng.normal(0, 0.27, (len(start), 3, 2))
    phase = np.empty((T, k), complex)
    for j in range(k):
        parts = []
        while sum(map(len, parts)) < T - 1:
            parts.append(pool[rng.integers(len(pool))])
        phase[:, j] = (
            np.exp(1j * rng.uniform(-np.pi, np.pi))
            * np.r_[1, np.concatenate(parts)[: T - 1]].cumprod()
        )
    amp = rng.uniform(4.0, 9.0, (1, k)) * np.exp(0.10 * rng.normal(size=(T, k)))
    if mode in ("scramble", "turnover_random"):
        phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (T, k)))
    elif mode == "switch":
        # Independent change points for different sources. The phase gate
        # never receives this mask, the period or the corruption label.
        period = rng.integers(8, 17, size=k)
        shift = rng.integers(0, 2 * period)
        corrupt = ((t[:, None] + shift) // period) % 2 == 1
        phase = np.where(
            corrupt, np.exp(1j * rng.uniform(-np.pi, np.pi, (T, k))), phase
        )
    elif mode not in ("faint", "blackout", "turnover"):
        raise ValueError(mode)
    alive = (t[:, None] >= birth) & (t[:, None] <= end)
    weight = (
        amp
        * phase
        * alive
        * np.where(visible, 1.0, 0.0 if mode == "blackout" else 0.35)
    )
    obs = field[:, 7:18, 7:18].reshape(T, -1) + np.einsum(
        "tk,tkl->tl", weight, atoms(psf, pos)
    )
    rim = np.maximum(*np.abs(np.mgrid[-12:13, -12:13])) >= 10
    noise = np.maximum(1.0, np.median(abs(field[:, rim]) ** 2) / np.log(2))
    # Fit all visible sources simultaneously. The residual can still include
    # weak sources with no supplied position at this time.
    coef = np.empty(frames.shape, complex)
    error = np.empty(frames.shape)
    residual = obs.copy()
    A = atoms(psf, loc)
    for h in np.unique(frames):
        ix = frames == h
        a = A[ix]
        inv = np.linalg.inv(a.conj() @ a.T + 0.25 * np.eye(len(a)))
        coef[ix] = inv @ a.conj() @ obs[h]
        error[ix] = noise * inv.diagonal().real
        residual[h] -= coef[ix] @ a
    y = np.full(len(start), -1)
    for j in range(k):
        ix = np.flatnonzero(src == j)
        y[ix[:-1]] = ix[1:]
    return Movie(start, loc, coef, error, residual, psf), dict(
        next=y, ids=src, count=alive.sum(1), pos=pos, birth=birth, end=end
    )


def graph(movie, phase):
    start, x, c = movie.start, movie.pos, movie.coef
    lag = start[None, :] - start[:, None] - 2
    i, j = np.where((lag >= 2) & (lag <= H))
    h = lag[i, j]
    v = (x[:, 2] - x[:, 0]) / 2
    delta = x[j, 0] - x[i, 2]

    def sq(a):
        return (a * a).sum(-1)

    # Estimate a diffusion scale from endpoint and velocity innovations.
    motion = np.column_stack(
        [
            sq(delta - 0.5 * h[:, None] * (v[i] + v[j])) / (0.15 + 0.022 * h**2),
            sq(v[j] - v[i]) / 0.08,
            sq(delta) / (0.15 + 0.012 * h**2),
            h / 5,
            (h / 5) ** 2,
        ]
    )
    level = np.log1p(abs(c).mean(1))
    energy = np.log1p(movie.variance.mean(1))
    # Integrate the midpoint prediction over Brownian positional uncertainty
    # using a symmetric four-point cubature rule.
    t = h // 2
    u = t / h
    centre = x[i, 2] + u[:, None] * delta
    sigma = 0.21 * np.sqrt(t * (1 - u))
    offsets = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]) * np.sqrt(2.0)
    residual = movie.residual[start[i] + 2 + t]
    if residual.shape[-1] == 625:
        # The native chains can occur near tile edges, so recenter the
        # periodic patch around the nearest integer midpoint.
        index = np.rint(centre).astype(int)
        centre = centre - index
        dz, dx = np.mgrid[-5:6, -5:6]
        flat = ((index[:, 0, None] + 12 + dz.ravel()) % 25) * 25 + (
            index[:, 1, None] + 12 + dx.ravel()
        ) % 25
        residual = np.take_along_axis(residual, flat, axis=1)
    template = atoms(movie.psf, centre[:, None] + sigma[:, None, None] * offsets).mean(
        1
    )
    z = (template.conj() * residual).sum(1) / ((abs(template) ** 2).sum(1) + 0.25)
    # Compare endpoint phase with both forward and backward forecasts.
    forecast = {}
    for kind in ["hold", "drift", "full"]:
        a, ka = nd.forecast(c[i], h, phase[kind], kind)
        b, kb = nd.forecast(c[j, ::-1], h, phase[kind], kind)
        left, kl = nd.forecast(c[i], t, phase[kind], kind)
        right, kr = nd.forecast(c[j, ::-1], h - t, phase[kind], kind)
        align = 0.5 * (
            (a.conj() * unit(c[j, 0])).real + (b.conj() * unit(c[i, 2])).real
        )
        mid = (0.5 * (left + right).conj() * unit(z)).real
        forecast[kind] = np.column_stack(
            [align, mid, np.log1p(np.minimum(ka, kb)), np.log1p(np.minimum(kl, kr))]
        )
    acoustic = np.column_stack(
        [
            abs(level[i] - level[j]),
            np.minimum(level[i], level[j]),
            np.maximum(energy[i], energy[j]),
            np.log1p(abs(z)),
        ]
    )
    return dict(
        start=start, i=i, j=j, h=h, motion=motion, amplitude=acoustic, **forecast
    )


def make(root, code, phase, prepared, mode="faint", copies=1):
    fields, psf = backgrounds(prepared)
    pool = phase_pool(root, code)
    out = []
    for rep in range(copies):
        for k in (4, 8):
            for idx, f in enumerate(fields):
                movie, truth = simulate(
                    f,
                    psf,
                    pool,
                    k,
                    10200000 + 10000 * code + 1000 * rep + 100 * k + idx,
                    mode,
                )
                out.append((graph(movie, phase), truth, k))
    return out


def native_mask(prepared, phase, code):
    """Hide localizations on intact magnitude chains. A proxy with selected easy cases."""
    data, _ = prepared
    fields, psf = backgrounds(prepared)
    chains = nd.iq.jb.hb.donors(data)["chains"]
    rng = np.random.default_rng(10200 + code)
    items = [[] for _ in fields]
    for a in chains:
        # Split at tile boundaries. Avoid assigning tiles from an unobserved ID.
        tile = (a[:, 1] // 25) * 8 + a[:, 2] // 25
        for part in np.split(a, np.flatnonzero(np.diff(tile)) + 1):
            if len(part) < 3:
                continue
            z, x = part[0, 1:] // 25
            items[8 * z + x].append(part)
    result = []
    for tile, tracks in enumerate(items):
        if not tracks:
            continue
        pieces = []
        for j, a in enumerate(tracks):
            s = 0
            while s + 3 <= len(a):
                pieces.append((int(a[s, 0]), j, a[s : s + 3, 1:] % 25 - 12))
                s += 3 + rng.integers(1, 7)
        rng.shuffle(pieces)
        pieces.sort(key=lambda z: z[0])
        start = np.array([z[0] for z in pieces])
        src = np.array([z[1] for z in pieces])
        loc = np.stack([z[2] for z in pieces])
        frames = start[:, None] + np.arange(3)
        signal = fields[tile].reshape(T, -1).astype(complex)
        rem = signal.copy()
        coeff = np.empty(frames.shape, complex)
        var = np.empty(frames.shape)
        noise = max(1.0, np.median(abs(signal) ** 2) / np.log(2))
        for time in np.unique(frames):
            ix = frames == time
            z, x = loc[ix].T + 12
            a = np.array(
                [np.roll(psf, (r, c), axis=(0, 1)) for r, c in zip(z, x)]
            ).reshape(-1, 625)
            inv = np.linalg.inv(a.conj() @ a.T + 0.25 * np.eye(len(a)))
            coeff[ix] = inv @ a.conj() @ signal[time]
            rem[time] -= coeff[ix] @ a
            var[ix] = noise * inv.diagonal().real
        movie = Movie(start, loc, coeff, var, rem, psf)
        y = np.full(len(start), -1)
        for j in range(len(tracks)):
            ix = np.flatnonzero(src == j)
            y[ix[:-1]] = ix[1:]
        result.append((graph(movie, phase), dict(next=y), len(tracks)))
    return result
