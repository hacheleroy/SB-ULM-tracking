"""Identifiability check with a separable Gaussian elevational beam."""

from . import moving_echo as me
from .gap_transfer import OUT
import sys, json
from pathlib import Path
import numpy as np


def pair(z, psf, rng, width=1.0):
    """Common in-plane trajectory and pre-event observations.
    Linear elevation motion starts at the event. Width is in nominal beam sigmas.
    """
    n = len(z)
    t = me.TIME
    v = rng.uniform(-0.25, 0.25, (n, 1, 2))
    loc = v * t[None, :, None]
    template = me.render(psf, loc)
    theta = (
        rng.uniform(-np.pi, np.pi, (n, 1))
        + t * rng.uniform(-1, 1, (n, 1))
        + rng.normal(0, 0.18, (n, len(t)))
    )
    gain = rng.uniform(5.0, 8.0, (n, 1)) * np.exp(1j * theta)
    speed = rng.uniform(0.55, 1.15, (n, 1))
    elevation = speed * np.maximum(t, 0)
    beam = np.exp(-0.5 * (elevation / width) ** 2)
    abrupt = z + template * (gain * (t <= 0))[:, :, None, None]
    exit_movie = z + template * gain[:, :, None, None] * beam[:, :, None, None]
    # Same received field from a source with zero elevation displacement
    # but an independently specified time-dependent scattering amplitude.
    fade_movie = z + template * (gain * beam)[:, :, None, None]
    return abrupt, exit_movie, fade_movie


def data(tiles, psf, code, width):
    rng = np.random.default_rng(21900 + code)
    bank = []
    err = 0.0
    for _ in range(4):
        t = rng.integers(3, 43, (64, 1)) + me.TIME
        z = tiles[np.arange(64)[:, None], t, 4:21, 4:21]
        a, b, c = pair(z, psf, rng, width)
        err = max(err, abs(b - c).max())
        for j, v in enumerate((a, b)):
            bank.append((me.signal_features(v[:, :8]), np.full(64, j)))
    return me.join(bank), err


def experiment(root):
    parts = []
    for code in (10, 11, 12):
        t, p = me.movie(root, code)
        parts.append(data(t[:, 48:], p, code, 1.0)[0])
    x, y = me.join(parts)
    models = {k: me.fit(a, y, 2) for k, a in x.items()}
    rows = {}
    for code in me.TEST:
        tiles, psf = me.movie(root, code)
        row = {}
        for w in (0.5, 1.0, 1.5):
            (x, y), err = data(tiles[:, 48:], psf, code, w)
            item = {"max_field_difference": float(err)}
            for k, f in x.items():
                p = me.infer(f, models[k])[:, 1]
                item[k] = dict(
                    accuracy=((p > 0.5) == y).mean(), brier=((p - y) ** 2).mean()
                )
            row[str(w)] = item
        rows[str(code)] = row
    return dict(models=models, movies=rows)


def main(root):
    me.acquire(root)
    (OUT / "elevational_exit.json").write_text(
        json.dumps(experiment(root), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
