"""Paired two-fragment control on measured backgrounds with injected identities."""

import numpy as np
from scipy.special import expit
from . import masked_iq as iq
from .ultra_bridge import classify


def pairs(pos, coef):
    """Right fragment in arbitrary order. Report signed straight minus swap costs."""
    x, y = pos[:, :3], pos[:, 3:]
    a, b = coef[:, :3], coef[:, 3:]
    v = (x[:, 2] - x[:, 0]) / 2
    w = (y[:, 2] - y[:, 0]) / 2

    def unit(z):
        return z / (abs(z) + 1.0e-6)

    def trend(z):
        return unit(z[:, 1:] * z[:, :-1].conj()).mean(1)

    l, r = trend(a), trend(b)

    def costs(order):
        u = w[:, order]
        gap = (y[:, 0, order] - x[:, 2]) / 4
        mag = abs(a).mean(1) - abs(b).mean(1)[:, order]
        phase = unit(b[:, 0, order] * a[:, 2].conj())
        reliability = abs(l * r[:, order])
        predicted = unit(l + r[:, order]) ** 4
        alignment = (phase * predicted.conj()).real
        return np.column_stack(
            [
                ((v - u) ** 2).sum((1, 2)),
                ((gap - (v + u) / 2) ** 2).sum((1, 2)),
                ((np.diff(x, 2, axis=1) - np.diff(y, 2, axis=1)[:, :, order]) ** 2).sum(
                    (1, 2, 3)
                ),
                (mag**2).sum(1),
                phase.real.sum(1),
                alignment.sum(1),
                (alignment * reliability).sum(1),
                (l * r[:, order].conj()).real.sum(1),
            ]
        )

    return costs([0, 1]) - costs([1, 0])


def generate(root, code):
    # 64 disjoint tiles x two clips. Both identities pass near the tile centre.
    rng = np.random.default_rng(61700 + code)
    movie = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    psf = np.zeros((25, 25), complex)
    psf[:9, :9] = iq.jb.hb.donors(movie[:48])["psf"]
    psf = np.roll(psf, (-4, -4), axis=(0, 1))
    t = np.array([-4, -3, -2, 2, 3, 4])
    field = (
        iq.tf.tiles(movie[68:88]).reshape(-1, 10, 25, 25)[:, t + 4].reshape(-1, 6, 625)
    )
    n = len(field)
    p = rng.uniform(-0.6, 0.6, (n, 1, 2, 2))
    v = rng.uniform(-0.55, 0.55, (n, 1, 2, 2))
    acc = rng.normal(0, 0.05, (n, 1, 2, 2))
    time = t[None, :, None, None]
    truth = p + time * v + 0.5 * time**2 * acc
    measured = truth + rng.normal(0, 0.27, truth.shape)

    def atoms(z):
        return np.array([iq.rb.cf.atom(psf, x) for x in z.reshape(-1, 2)]).reshape(
            n, 6, 2, 625
        )

    A = atoms(measured)
    B = atoms(truth)
    # Ridge deblend both sources simultaneously at noisy supplied positions.
    D = np.linalg.solve(A.conj() @ A.swapaxes(-2, -1) + 0.1 * np.eye(2), A.conj())
    clutter = (D @ field[..., None])[..., 0]
    response = D @ B.swapaxes(-2, -1)
    phase = (
        rng.uniform(-np.pi, np.pi, (n, 1, 2))
        + t[None, :, None] * rng.uniform(-0.45, 0.45, (n, 1, 2))
        + rng.normal(0, 0.12, (n, 6, 2))
    )
    jump = rng.uniform(-np.pi, np.pi, (n, 1, 2)) * (t > 0)[None, :, None]
    amp = rng.uniform(4, 9, (n, 1, 2)) * np.exp(rng.normal(0, 0.1, (n, 6, 2)))
    swap = rng.random(n) < 0.5
    measured[swap, 3:] = measured[swap, 3:, ::-1]
    result = {}
    for name, theta in [
        ("persistent", phase),
        ("reset", phase + jump),
        ("independent", rng.uniform(-np.pi, np.pi, phase.shape)),
    ]:
        coef = clutter + (response @ (amp * np.exp(1j * theta))[..., None])[..., 0]
        coef[swap, 3:] = coef[swap, 3:, ::-1]
        result[name] = pairs(measured, coef)
    return result, ~swap


def run(root):
    train = [generate(root, k) for k in (10, 11)]
    X = np.vstack([x for rows, _ in train for x in rows.values()])
    y = np.concatenate([truth for rows, truth in train for _ in rows])
    scale = np.maximum(X.std(0), 0.0001)

    # No intercept, so exchanging the two heads complements the probability.
    def design(x, key):
        cols = {
            "motion": [0, 1, 2],
            "amplitude": [0, 1, 2, 3],
            "phase": [0, 1, 2, 4, 5, 6, 7],
            "complex": list(range(8)),
            "raw": list(range(8)),
        }[key]
        z = x[:, cols] / scale[cols]
        return z if key == "raw" else np.clip(z, -3.0, 3.0)

    fits = {
        key: classify(design(X, key), y)
        for key in ("motion", "amplitude", "phase", "complex", "raw")
    }
    rows = {}
    for code in iq.TEST:
        observations, truth = generate(root, code)
        stats = {}
        for name, x in observations.items():
            stats[name] = {}
            for key, w in fits.items():
                s = design(x, key) @ w
                stats[name][key] = dict(
                    accuracy=((s > 0) == truth).mean(),
                    brier=((expit(s) - truth) ** 2).mean(),
                    nll=np.logaddexp(0, np.where(truth, -s, s)).mean(),
                )
        rows[str(code)] = stats
    summary = {}
    for mode in stats:
        summary[mode] = {}
        for key in fits:
            summary[mode][key] = {
                field: np.mean(
                    [
                        np.mean(
                            [
                                r[mode][key][field]
                                for k, r in rows.items()
                                if (15 if k == "25" else int(k)) == mouse
                            ]
                        )
                        for mouse in range(13, 21)
                    ]
                )
                for field in ("accuracy", "brier", "nll")
            }
    return dict(summary=summary, rows=rows, per_movie=len(truth))
