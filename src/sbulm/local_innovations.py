"""Masked complex innovations, with a paired point-source sensitivity test."""

import numpy as np
from . import masked_iq as iq


def context(model, obs):
    if obs.shape[1:] != (9, 25, 25):
        raise ValueError("Only the nine visible frames are allowed")
    level = iq.jb.level(obs, model[1].mean())
    base = np.zeros_like(obs[:, 0])
    residual = np.zeros_like(obs)
    for a in np.unique(level):
        ix = level == a
        P, W = iq.jb.operators(iq.jb.augmented(model, a), True)
        F = np.fft.fft2(obs[ix])
        base[ix] = np.fft.ifft2(np.einsum("xyj,bjxy->bxy", W, F))
        # Leave one visible frame out under the nine-frame Gaussian.
        normalized = P / np.diagonal(P, axis1=-2, axis2=-1)[..., None]
        residual[ix] = np.fft.ifft2(np.einsum("xyij,bjxy->bixy", normalized, F))
    features = []
    for t in (2, 3, 4, 5):
        for i, j in [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]:
            features.append(residual[:, t, 5 + i : 20 + i, 5 + j : 20 + j].ravel())
    # A bank of linear tracks, with phase increment estimated from
    # disjoint pairs spanning neither the masked frame nor its value.
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            a, b, c, d = [
                obs[:, t, 5 + h * dz : 20 + h * dz, 5 + h * dx : 20 + h * dx].ravel()
                for t, h in [(2, -2), (3, -1), (4, 1), (5, 2)]
            ]
            phase = b * a.conj() + d * c.conj()
            phase /= abs(phase) + 1.0
            features.append(
                0.5 * (b * phase + c * phase.conj()) - base[:, 5:20, 5:20].ravel()
            )
    return (
        base[:, 5:20, 5:20].ravel(),
        np.column_stack(features).astype(complex),
        iq.peak_support(obs),
    )


def fit(x, y, mask):
    if not mask.any():
        raise ValueError("No local training support")
    z = x[mask]
    G = z.conj().T @ z
    penalty = 0.1 * np.diag(G).real.mean() + 1.0e-6
    return np.linalg.solve(G + penalty * np.eye(len(G)), z.conj().T @ y[mask])


def estimators(train, y, rng):
    base, x, near = train
    error = y - base
    return {
        "global": fit(x, error, np.ones(len(x), bool)),
        "random": fit(x, error, rng.permutation(near)),
        "local": fit(x, error, near),
        "local_linear": fit(x[:, :20], error, near),
    }


def predict(data, weights):
    base, x, mask = data
    pred = {"background": base}
    for key, w in weights.items():
        pred[key] = base + mask * (x[:, : len(w)] @ w)
    return pred


def probe(prefix, n, rng):
    psf = np.zeros((25, 25), complex)
    psf[:9, :9] = iq.jb.hb.donors(prefix)["psf"]
    psf = np.roll(psf, (-4, -4), axis=(0, 1))
    speed = rng.uniform(-0.6, 0.6, (n, 2))
    offset = rng.uniform(-0.5, 0.5, (n, 2))
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    t = np.arange(-4, 6)
    phase = phase + rng.uniform(-0.7, 0.7, (n, 1)) * t
    atoms = np.array(
        [[iq.rb.cf.atom(psf, x + h * v) for h in t] for x, v in zip(offset, speed)]
    )
    return (8 * atoms * np.exp(1j * phase[..., None, None])).astype("F")


def run(root, code):
    rng = np.random.default_rng(92700 + code)
    movie = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    model = iq.jb.covariance(movie[:48])
    obs, y = iq.split(movie, 48)
    train = context(model, obs)
    weights = estimators(train, y.numpy(), rng)
    held, z = iq.split(movie, 68)
    data = context(model, held)
    pred = predict(data, weights)
    near = data[2]
    target = z.numpy()
    energy = abs(target) ** 2
    scores = {}
    for key, mean in pred.items():
        err = abs(mean - target) ** 2
        scores[key] = dict(
            nmse=err.sum() / energy.sum(), peaks=err[near].sum() / energy[near].sum()
        )
    # Measure the incremental response on a known source using paired copies
    # of the same held-out clip. The network never trains on these probes.
    signal = probe(movie[:48], len(held), rng)
    observed = np.delete(signal, 4, axis=1)
    source = signal[:, 4, 5:20, 5:20].ravel()
    for mode, add in [
        ("coherent", observed),
        (
            "scrambled",
            observed
            * np.exp(
                1j * rng.uniform(-np.pi, np.pi, (*observed.shape[:2], 1, 1))
            ).astype("F"),
        ),
    ]:
        new = predict(context(model, held + add), weights)
        for key, mean in new.items():
            scores[key][mode] = np.sum(abs((mean - pred[key]) - source) ** 2) / np.sum(
                abs(source) ** 2
            )
    return dict(
        train_pixels=int(train[2].sum()), peak_pixels=int(near.sum()), scores=scores
    )


def summarize(rows):
    # Animal 15 has two acquisitions. Average those before paired resampling.
    animals = sorted(set(15 if k == "25" else int(k) for k in rows))
    rng = np.random.default_rng(9797)
    idx = rng.integers(len(animals), size=(10000, len(animals)))

    def values(name, field):
        return np.array(
            [
                np.mean(
                    [
                        r["scores"][name][field]
                        for k, r in rows.items()
                        if (15 if k == "25" else int(k)) == a
                    ]
                )
                for a in animals
            ]
        )

    out = {}
    for key in next(iter(rows.values()))["scores"]:
        out[key] = {}
        for field in ("nmse", "peaks", "coherent", "scrambled"):
            x = values(key, field)
            d = x - values("background", field)
            out[key][field] = dict(
                mean=x.mean(),
                delta=d.mean(),
                improved=int((d < 0).sum()),
                interval=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
            )
    return dict(animals=animals, summary=out, rows=rows)
