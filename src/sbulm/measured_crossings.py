"""Controlled crossing replay in measured, focused, pre-contrast matrix noise."""

import json, sys
import numpy as np
from scipy.special import softmax
from .elevation_paths import (
    TIME,
    SNR,
    dictionary,
    lateral,
    partitions,
    response,
    observations,
    likelihood,
    summary,
    envelope,
)
from .matrix_events import PhantomReader, focus, line
from .retention_law import OUT, read


def background(folder):
    import h5py, hdf5plugin

    with h5py.File(PhantomReader(folder), "r") as f:
        ref = f["custom/computed_references"]
        mask = ref["tube_mask"][()]
        xyz = ref["coordinates"][()]
        points = np.vstack([line(xyz[mask == i].astype(float)) for i in [1, 2]])
        e = f["probe/probe_geometry"][()].astype(float)
        scan = f["tracks/track_0/scan"]
        c, fc, t0, origin = [
            scan[k][()].item()
            for k in (
                "sound_speed",
                "demodulation_frequency",
                "initial_times",
                "focus_distances",
            )
        ]
        gain = scan["tgc_gain_curve"][()].reshape(-1)
        clips = []
        for t in [0, 2000]:
            raw = f["tracks/track_0/data/raw_data"][t : t + 144, 0].astype("f")
            iq = raw[..., 0] + 1j * raw[..., 1]
            clips.append(focus(points, e, c, fc, t0, origin, gain, iq - iq.mean(0)))
    return np.array(clips), points * 1e3, e * 1e3, 1e3 * c / fc


def ramps(centres, e, wl, x, y):
    p = centres[:, None, None, :] + np.stack([x, y, np.zeros_like(x)], axis=-1)
    r = np.linalg.norm(centres[:, None] - e, axis=-1)
    d = sum((p[..., j, None] - e[:, j]) ** 2 for j in range(3))
    return np.exp(2j * np.pi * (r[:, None, None, :] - np.sqrt(d)) / wl)


def run(folder):
    clips, points, e, wl = background(folder)
    rng = np.random.default_rng(12819)
    y, k = dictionary()
    x = lateral(k)
    centres = np.repeat(points, 9, 0)
    n = len(centres)
    idx = rng.integers(len(k), size=n)
    yt = (
        y[idx]
        + rng.uniform(-0.4, 0.4, (n, 1, 2))
        + rng.uniform(-0.55, 0.55, (n, 1, 2)) * (1 - TIME[None, :, None] ** 2)
    )
    xt = x[idx] + rng.normal(0, 0.22, yt.shape)
    amp = np.sqrt(SNR / 2) * (
        rng.normal(size=yt.shape) + 1j * rng.normal(size=yt.shape)
    )
    true = ramps(centres, e, wl, xt, yt)
    result = dict(n=n, methods={})
    threshold = read("elevation_paths")["conditions"]["curved"]["matrix"]["band"]["q"]
    for mode in ("horizontal", "halves", "strips_x", "strips_y", "matrix"):
        labels = partitions(e, mode)
        group = np.eye(labels.max() + 1)[labels]
        w = group / np.sqrt(group.sum(0))
        z = clips.transpose(0, 1, 3, 2) @ w
        # Scale each location using the other 144-frame pre-bolus segment.
        scale = np.sqrt(np.mean(abs(z[0]) ** 2, axis=(1, 2)))
        noise = (z[1] / scale[:, None, None]).reshape(n, 16, -1)[:, : len(TIME)]
        hs = (true @ w / np.sqrt(len(e))).swapaxes(-1, -2)
        obs = observations(hs, amp, noise)
        h = response(e, wl, x, y, labels)
        logp = likelihood(h, obs)
        result["methods"][mode] = summary(logp, k, y, k[idx], yt)
        if mode == "matrix":
            scores, width = envelope(softmax(logp, axis=1), y, yt)
            result["band"] = dict(
                simultaneous=float((scores <= threshold).mean()),
                width=float(2 * threshold * width.mean()),
            )
    (OUT / "measured_crossings.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
