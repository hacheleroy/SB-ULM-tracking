"""Capture histories at fixed IQ sites. The absent state includes local exit."""

import numpy as np
from scipy.ndimage import maximum_filter
from . import masked_iq as iq

H = 20
BINS = np.array([1.6, 2.5, 4.0, 6.0])
K = len(BINS) + 1
DETECT = 3


def norm(x):
    return x / x.sum(axis=-1, keepdims=True)


def movie(root, code):
    raw = np.load(root / f"iq{iq.IDS.get(code,code)}.npy")
    f = iq.tf.split_movie(raw)
    psf = iq.jb.hb.donors(f[:48])["psf"]
    tiles = iq.tf.tiles(f)
    scale = np.median(abs(tiles[:, :48]), axis=(1, 2, 3))
    return tiles / np.maximum(scale[:, None, None, None], 1e-6), psf


def native(tiles, seed, return_tile=False):
    # Select sites only at enrollment. Never follow a precomputed track.
    rng = np.random.default_rng(seed)
    obs = []
    background = []
    sites = []
    for t in (0, 24):
        a = abs(tiles[:, t])
        peak = (maximum_filter(a, (1, 5, 5)) == a) & (a >= 4)
        peak[:, [0, -1], :] = False
        peak[:, :, [0, -1]] = False
        ix, z, x = np.where(peak)
        sites.extend(ix)

        def series(z, x):
            crop = [
                abs(tiles[ix, t + 1 : t + 1 + H, z + i, x + j])
                for i in (-1, 0, 1)
                for j in (-1, 0, 1)
            ]
            return np.digitize(np.maximum.reduce(crop), BINS)

        obs.append(series(z, x))
        background.append(
            series(rng.integers(1, 24, len(z)), rng.integers(1, 24, len(x)))
        )
    if return_tile:
        return np.vstack(obs), np.array(sites)
    return np.vstack(obs), np.vstack(background)


def inject(tiles, psf, seed, survival, fade=0.25, back=0.4, return_tile=False):
    """Independent one-source replicates per patch with known latent states."""
    rng = np.random.default_rng(seed)
    n = 1024
    a = np.arange(n) % len(tiles)
    t = rng.integers(0, 48 - H, n)
    z, x = rng.integers(1, 24, (2, n))
    crop = np.stack(
        [
            tiles[
                a[:, None],
                t[:, None] + np.arange(H + 1),
                z[:, None] + i,
                x[:, None] + j,
            ]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
        ],
        2,
    )
    alive = np.cumprod(rng.random((n, H)) < survival, axis=1)
    state = np.zeros((n, H + 1), int)
    for k in range(H):
        faint = rng.random(n) < np.where(state[:, k] == 0, fade, 1 - back)
        state[:, k + 1] = np.where(alive[:, k], faint.astype(int), 2)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, (n, H + 1)))
    amp = np.array([6.5, 2.2, 0])[state] * np.exp(rng.normal(0, 0.13, phase.shape))
    response = crop + (amp * phase)[:, :, None] * psf[3:6, 3:6].reshape(1, 1, 9)
    obs = np.digitize(abs(response).max(2), BINS)
    keep = obs[:, 0] >= DETECT
    if return_tile:
        return obs[keep, 1:], state[keep, 1:], None, a[keep]
    return obs[keep, 1:], state[keep, 1:], np.digitize(abs(crop[keep, 1:]).max(2), BINS)


def prior(root):
    counts = np.ones((3, K))
    for code in (10, 11):
        tiles, psf = movie(root, code)
        y, latent, _ = inject(tiles[:, :48], psf, 11600 + code, 0.9)
        np.add.at(counts, (latent.ravel(), y.ravel()), 1.0)
    return norm(counts)


def kernel(survival, visible):
    n = len(visible)
    a = np.zeros((n + 1, n + 1))
    a[:-1, :-1] = survival * visible
    a[:-1, -1] = 1 - survival
    a[-1, -1] = 1
    return a


def messages(y, A, E):
    # Enrollment at t=0 in the bright state. y contains only future samples.
    n, h = y.shape
    alpha = np.zeros((h + 1, n, len(E)))
    alpha[0, :, 0] = 1
    prob = np.empty((h, n, K))
    for t in range(h):
        p = alpha[t] @ A
        prob[t] = p @ E
        alpha[t + 1] = norm(p * E.T[y[:, t]])
    gamma = np.empty_like(alpha[1:])
    trans = np.zeros_like(A)
    b = np.ones_like(alpha[0])
    for t in reversed(range(h)):
        gamma[t] = norm(alpha[t + 1] * b)
        v = E.T[y[:, t]] * b
        b = v @ A.T
        c = (alpha[t] * b).sum(1, keepdims=True)
        trans += A * (alpha[t].T @ (v / c))
        b /= c
    return prob, gamma, trans


def learn(y, background, base, two=False, centre=0.90, steps=30, reentry=False):
    # Death/exit hazard shared by bright and faint sources. Fix the background
    # histogram on random sites. Shrink live emissions toward labelled injections.
    start = np.ones((1, 1)) if two else np.array([[0.75, 0.25], [0.4, 0.6]])
    bg = norm(np.bincount(background.ravel(), minlength=K) + 1.0)
    e0 = base[: len(start)]
    E = np.vstack([e0, bg])
    A = kernel(centre, start)
    if reentry:
        A[-1] = [0.1, 0.1, 0.8]
    for _ in range(steps):
        _, g, c = messages(y, A, E)
        s = (c[:-1, :-1].sum() + 100 * centre) / (c[:-1].sum() + 100)
        A = kernel(s, norm(c[:-1, :-1] + 50 * start))
        if reentry:
            A[-1] = norm(c[-1] + np.array([5.0, 5.0, 40.0]))
        for j in range(len(start)):
            cnt = np.bincount(y.ravel(), g[:, :, j].T.ravel(), minlength=K)
            E[j] = norm(cnt + 120 * e0[j])
    return A, E


def markov(y, test):
    prev = np.column_stack([np.full(len(y), K), y[:, :-1]])
    table = np.ones((K + 1, K))
    np.add.at(table, (prev.ravel(), y.ravel()), 1)
    idx = np.column_stack([np.full(len(test), K), test[:, :-1]])
    return norm(table)[idx.T]


def forecast(y, p):
    hit = y >= DETECT
    ph = p[:, :, DETECT:].sum(2).T
    mass = np.take_along_axis(p, y.T[:, :, None], 2)[:, :, 0]
    return dict(
        nll=-np.log(mass).mean(),
        brier=((ph - hit) ** 2).mean(),
        detected=hit.mean(),
        forecast=ph.mean(),
    )


def first_miss(y, prob, latent):
    lost = y < DETECT
    keep = np.flatnonzero(lost.any(1))
    time = lost[keep].argmax(1)
    p = prob[keep, time]
    rec = dict(misses=len(p), prob=p.mean())
    if latent is not None:
        truth = latent[keep, time] != 2
        rec.update(
            observed=truth.mean(),
            error=((p - truth) ** 2).mean(),
            all_gone=truth.mean(),
            all_alive=1 - truth.mean(),
        )
    return rec


def analyze(train, control, test, base, truth=None):
    out = dict(
        n_train=len(train), n_test=len(test), markov=forecast(test, markov(train, test))
    )
    for label, two, centre in [
        ("binary", True, 0.9),
        ("joint", False, 0.9),
        ("short", False, 0.7),
        ("long", False, 0.99),
        ("reentry", False, 0.9),
    ]:
        A, E = learn(train, control, base, two, centre, reentry=label == "reentry")
        p, g, _ = messages(test, A, E)
        alive = 1 - g[:, :, -1].T
        rec = dict(
            **forecast(test, p),
            A=A.tolist(),
            E=E.tolist(),
            survival=1 - A[0, -1],
            bright=E[0, DETECT:].sum(),
            faint=E[-2, DETECT:].sum(),
            **first_miss(test, alive, truth),
        )
        if truth is not None:
            rec.update(alive_brier=((alive - (truth != 2)) ** 2).mean())
        out[label] = rec
    return out


def study(root, code, base):
    tiles, psf = movie(root, code)
    group = (np.arange(64) // 8 + np.arange(64) % 8) % 2
    out = {}
    for label, s, fade, back in [
        ("native", 0, 0, 0),
        ("short", 0.80, 0.25, 0.4),
        ("long", 0.96, 0.25, 0.4),
        ("fading", 0.96, 0.5, 0.2),
    ]:
        if label == "native":
            train, bg = native(tiles[:, :48], 11700 + code)
            test, sites = native(tiles[:, 48:], 11800 + code, True)
            tags = group[sites]
            truth = None
        else:
            train, _, bg = inject(tiles[:, :48], psf, 11900 + code, s, fade, back)
            test, truth, _, tags = inject(
                tiles[:, 48:], psf, 12000 + code, s, fade, back, True
            )
            tags = group[tags]
        results = analyze(train, bg, test, base, truth)
        A = np.array(results["joint"]["A"])
        E = np.array(results["joint"]["E"])
        pr = np.empty((H, len(test), K))
        alive = np.empty(test.shape)
        for k in (0, 1):
            # Draw random sites independently of any simulated source.
            data = tiles[group != k, 48:]
            rng = np.random.default_rng(12500 + 2 * code + k)
            z, x = rng.integers(1, 24, (2, 2048))
            i = np.arange(len(z)) % len(data)
            u = rng.integers(0, 48 - H, len(z))
            values = np.maximum.reduce(
                [
                    abs(
                        data[
                            i[:, None],
                            u[:, None] + np.arange(1, H + 1),
                            z[:, None] + dz,
                            x[:, None] + dx,
                        ]
                    )
                    for dz in (-1, 0, 1)
                    for dx in (-1, 0, 1)
                ]
            )
            E[-1] = norm(
                np.bincount(np.digitize(values, BINS).ravel(), minlength=K) + 1.0
            )
            p, g, _ = messages(test[tags == k], A, E)
            pr[:, tags == k] = p
            alive[tags == k] = 1 - g[:, :, -1].T
        rec = dict(**forecast(test, pr), **first_miss(test, alive, truth))
        if truth is not None:
            rec.update(alive_brier=((alive - (truth != 2)) ** 2).mean())
        results["adapt"] = rec
        out[label] = results
    return out


def main(root):
    from .cover_study import TEST
    from .gap_transfer import OUT, acquire
    import json

    acquire(root)
    base = prior(root)
    rows = {str(code): study(root, code, base) for code in TEST}
    (OUT / "capture_model.json").write_text(
        json.dumps(dict(base=base.tolist(), movies=rows), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    from pathlib import Path
    import sys

    main(Path(sys.argv[1]))
