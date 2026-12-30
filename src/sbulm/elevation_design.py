"""Which extra apertures distinguish axial-plane fading from elevation motion?"""

import json
import numpy as np
from scipy.stats import rankdata
from .gap_transfer import OUT

BETA = 4 * np.pi * np.sin(np.deg2rad(5.0))  # sigma=2 wavelengths, transmit phase only
DESIGNS = {
    "azimuth": (0.0, 0.0),
    "steer": (0.0, BETA),
    "offset": (0.65, 0.0),
    "hybrid": (0.65, BETA),
}
SPEEDS = np.r_[-np.linspace(0.15, 0.75, 13), np.linspace(0.15, 0.75, 13)]


def manifold(z, d, beta):
    # z and receive-beam shifts in Gaussian standard deviations.
    # Equal split of transmit energy. Common phase and scatterer strength unknown.
    sign = np.array([-1.0, 1.0])
    u = np.asarray(z)[..., None]
    return np.exp(-0.5 * (u - d * sign) ** 2 + 1j * beta * u * sign) / np.sqrt(2.0)


def information(z, d, beta):
    h = manifold(z, d, beta)
    dh = h * (-np.asarray(z)[..., None] + np.array([-1, 1]) * (d + 1j * beta))
    proj = dh - h * ((h.conj() * dh).sum(-1) / np.sum(abs(h) ** 2, -1))[..., None]
    return 2 * np.sum(abs(proj) ** 2, -1)


def score(y, d, beta):
    # Profile one complex coefficient per frame. Compare the best signed
    # linear elevation drift to a stationary source of arbitrary gain.
    if d == 0.0 and beta == 0.0:
        return np.zeros(len(y))
    z = np.r_[0, SPEEDS][:, None] * np.arange(1, y.shape[1] + 1)
    h = manifold(z, d, beta)
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    win = np.zeros((len(y), len(h)))
    for it in range(y.shape[1]):
        win += abs(y[:, it] @ h[:, it].conj().T) ** 2
    return win[:, 1:].max(1) - win[:, 0]


def signals(n, seed, snr, design, stress=False):
    rng = np.random.default_rng(seed)
    d, beta = DESIGNS[design]
    u = rng.uniform(0.15, 0.75, (n, 1)) * rng.choice([-1, 1], (n, 1))
    z = u * np.arange(1, 5)
    amp = 10 ** (snr / 20) * np.exp(1j * rng.uniform(-np.pi, np.pi, z.shape))
    err = np.ones((n, 1, 2), complex)
    if stress:
        err = np.exp(
            rng.normal(0, 0.15, err.shape) + 1j * rng.normal(0, 0.35, err.shape)
        )
    noise = (rng.normal(size=(n, 4, 2)) + 1j * rng.normal(size=(n, 4, 2))) / np.sqrt(2)
    # Matched attenuation in the reference centred beam.
    loss = amp * np.exp(-z * z / 2)
    a = noise + err * loss[..., None] * manifold(0.0, d, beta)
    b = noise + err * amp[..., None] * manifold(z, d, beta)
    if stress == "reference":
        # Four extra observations at a known in-plane position. Correct the
        # relative phase only, preserving circular noise variance.
        ref = amp[..., None] * manifold(0.0, d, beta) * err
        ref += (rng.normal(size=ref.shape) + 1j * rng.normal(size=ref.shape)) / np.sqrt(
            2
        )
        phase = np.angle(np.sum(ref[:, :, 1] * ref[:, :, 0].conj(), axis=1))
        for data in (a, b):
            data[:, :, 1] *= np.exp(-1j * phase[:, None])
    return a, b


def trial(snr, key, stress, n=4096):
    d, beta = DESIGNS[key]
    dev = score(signals(n, 12201, snr, key)[0], d, beta)
    cut = np.quantile(dev, 0.95)
    a, b = signals(n, 12202, snr, key, stress)
    null = score(a, d, beta)
    exit = score(b, d, beta)
    ranks = rankdata(np.r_[null, exit])
    auc = (ranks[n:].sum() - n * (n + 1) / 2) / n**2
    # When all scores tie, use a randomized test of nominal size .05.
    fpr, tpr = (
        (0.05, 0.05)
        if not d and not beta
        else ((null > cut).mean(), (exit > cut).mean())
    )
    return dict(auc=auc, fpr=fpr, tpr=tpr, threshold=cut, max_iq_delta=abs(a - b).max())


def main():
    grid = np.linspace(-2, 2, 81)
    rows = {
        key: dict(
            d=d,
            beta=b,
            info=information(grid, d, b).tolist(),
            nominal={str(s): trial(s, key, False) for s in (-5, 0, 5, 10, 15, 20)},
            stress=trial(10, key, True),
            reference=trial(10, key, "reference"),
        )
        for key, (d, b) in DESIGNS.items()
    }
    (OUT / "elevation_design.json").write_text(
        json.dumps(dict(z=grid.tolist(), designs=rows, n=4096), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
