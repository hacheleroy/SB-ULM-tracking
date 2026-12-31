"""Idealized row-column transfer: two orthogonal receive events with correlated amplitudes."""

import sys, json
import numpy as np
from .retention_law import OUT
from .elevation_paths import (
    geometry,
    dictionary,
    lateral,
    likelihood,
    observations,
    summary,
    N,
    TIME,
    SNR,
)


def lines(x, y, wl, depth=78.0):
    # Separable cylindrical wave model. Long axis uniform, no lens or
    # edge waves. Four contiguous sub-apertures in the resolved direction.
    coord = (np.arange(32) - 15.5) * 0.5
    ref = np.hypot(depth, coord)

    def axis(q):
        r = np.hypot(depth, q[..., None] - coord)
        z = np.exp(2j * np.pi * (ref - r) / wl)
        return z.reshape(*q.shape, 4, 8).mean(-1).swapaxes(-1, -2) / np.sqrt(8)

    return np.concatenate((axis(x), axis(y)), axis=-2)


def paired(h, rho):
    # Factor the two-shot covariance for each source. Unit marginal
    # amplitude variance per shot, total boresight steering norm one.
    a, b = np.split(h, 2, axis=-2)
    return np.concatenate(
        [
            np.concatenate([a, np.zeros_like(a)], -1),
            np.concatenate([rho * b, np.sqrt(1 - rho**2) * b], -1),
        ],
        -2,
    )


def run(root):
    _, wl = geometry(root)
    y, k = dictionary()
    x = lateral(k)
    # Same off-grid truth distribution as the matrix test.
    rng = np.random.default_rng(128)
    idx = rng.integers(len(y), size=N)
    shift = rng.uniform(-0.4, 0.4, (N, 1, 2))
    bend = rng.uniform(-0.55, 0.55, (N, 1, 2))
    yc = y[idx] + shift + bend * (1 - TIME[None, :, None] ** 2)
    xc = x[idx] + rng.normal(0, 0.22, x[idx].shape)
    h = lines(x, y, wl)
    sim = lines(xc, yc, wl)

    def normal(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    a = normal((N, len(TIME), 4)) * np.sqrt(SNR)
    noise = normal((N, len(TIME), 8))
    results = {}
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        iq = observations(paired(sim, rho), a, noise)
        row = {}
        for key, r in [("known", rho), ("assumed", 1.0)]:
            l = likelihood(paired(h, r), iq)
            row[key] = summary(l, k, y, k[idx], yc)
        print(rho, [(v["accuracy"], v["brier"]) for v in row.values()], flush=True)
        results[str(rho)] = row
    (OUT / "rca_pair.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
