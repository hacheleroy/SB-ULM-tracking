"""Elevation sign test using measured matrix IQ and known phantom tube geometry."""

import sys, json
import numpy as np
from scipy.stats import rankdata
from .flow_ranges import PhantomReader
from .retention_law import OUT

OFFSETS = [0.6, 1.2, 2.4, 3.6]
CLIPS = [0, 16000, 18000]


def line(points):
    mu = points.mean(0)
    v = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    x = np.linspace(-0.036, 0.028, 48)
    return mu + ((x - mu[0]) / v[0])[:, None] * v


def offset(x, delta):
    # Change elevation along a circular arc, preserving x and slant range.
    r = np.linalg.norm(x[:, 1:], axis=1)
    angle = np.arctan2(x[:, 1], x[:, 2]) + delta / r
    return np.c_[x[:, 0], r * np.sin(angle), r * np.cos(angle)]


def focus(p, e, c, fc, t0, origin, gain, raw):
    tx = np.linalg.norm(p - [0, 0, origin], axis=1) - abs(origin)
    rx = np.linalg.norm(p[:, None] - e, axis=2)
    tau = (tx[:, None] + rx) / c
    k = (tau - t0) * fc
    i = np.floor(k).astype(int)
    assert i.min() >= 0 and i.max() + 1 < len(gain)
    w = np.exp(2j * np.pi * fc * tau)
    out = np.zeros((len(p), len(e), len(raw)), np.complex64)
    for j in [0, 1]:
        b = w * (1 - np.abs(k - i - j)) / gain[i + j]
        out += b[..., None] * raw[:, i + j, np.arange(len(e))].transpose(1, 2, 0)
    return out


def cross(u, mask):
    a, b = u[:, mask].mean(1), u[:, ~mask].mean(1)
    return (a * b.conj()).sum(-1) / np.maximum(
        np.sqrt((abs(a) ** 2).sum(-1) * (abs(b) ** 2).sum(-1)), 1e-20
    )


def phase_score(u, mask):
    # Ratios are invariant to a common complex gain per 16-frame packet.
    a, b = [
        u[:, m].mean(1).reshape(-1, 2, 48, 9, 16).astype(complex) for m in (mask, ~mask)
    ]
    norm = (abs(a) ** 2 + abs(b) ** 2).sum(-1)
    cross_term = (a * b.conj()).sum(-1)
    power = np.maximum(norm, 1e-24)
    return dict(
        complex=1 - 2 * cross_term.real / power,
        magnitude=1 - 2 * (abs(a) * abs(b)).sum(-1) / power,
        angle=1 - np.cos(np.angle(cross_term)),
    )


def auc(a, b):
    n, m = a.size, b.size
    z = rankdata(np.r_[a.ravel(), b.ravel()])
    return float((z[n:].sum() - m * (m + 1) / 2) / (m * n))


def contrast(baseline, test, clip):
    # Duplicate centre scores to match the two imposed signs.
    a = np.broadcast_to(baseline, test.shape)
    return [
        dict(
            auc=auc(x, y),
            paired=float(np.mean(y > x) + 0.5 * np.mean(y == x)),
            above_cut=float(np.mean(y > threshold)),
            false_alarm=float(np.mean(x > threshold)),
            threshold=float(threshold),
        )
        for x, y, threshold in zip(
            a.transpose(1, 0, 2, 3), test.transpose(1, 0, 2, 3), clip
        )
    ]


def study(raw, e, points, params, cuts):
    raw = raw - raw.mean(0)
    masks = dict(
        elevation=e[:, 1] > 0,
        azimuth=e[:, 0] > 0,
        interleaved=np.searchsorted(np.unique(e[:, 1]), e[:, 1]) % 2 == 1,
    )
    assert all(x.sum() == 128 for x in masks.values())
    rows = {}
    centre = focus(points, e, *params, raw)
    base = {name: phase_score(centre, mask) for name, mask in masks.items()}
    if cuts is None:
        cuts = {
            key: {a: np.quantile(t, 0.95, axis=(0, 2, 3)) for a, t in v.items()}
            for key, v in base.items()
        }
    for mm in OFFSETS:
        # True axis is either above or below the trial focus.
        p = np.vstack([offset(points, -s * mm / 1000) for s in (1, -1)])
        z = focus(p, e, *params, raw)
        rows[str(mm)] = {}
        for name, mask in masks.items():
            r = cross(z, mask).reshape(2, 2, 48)
            signed = r * np.array([1, -1])[:, None, None]
            rows[str(mm)][name] = dict(
                scores={
                    a: contrast(base[name][a], t, cuts[name][a])
                    for a, t in phase_score(z, mask).items()
                },
                accuracy=(signed.imag > 0).mean((0, 2)).tolist(),
                margin=np.mean(signed.imag, (0, 2)).tolist(),
                coherence=np.mean(abs(r), (0, 2)).tolist(),
                by_station=np.round(signed.imag, 6).tolist(),
            )
    return rows, cuts


def run(root):
    import h5py, hdf5plugin

    with h5py.File(PhantomReader(root), "r") as f:
        g = f["custom/computed_references"]
        m = g["tube_mask"][()]
        grid = g["coordinates"][()]
        points = np.vstack([line(grid[m == i].astype(float)) for i in [1, 2]])
        e = f["probe/probe_geometry"][()].astype(float)
        s = f["tracks/track_0/scan"]
        c, fc, t0, origin = [
            s[k][()].item()
            for k in (
                "sound_speed",
                "demodulation_frequency",
                "initial_times",
                "focus_distances",
            )
        ]
        assert s["sampling_frequency"][()].item() == fc
        params = c, fc, t0, origin, s["tgc_gain_curve"][()].reshape(-1)
        results = dict(fc=fc, c=c, centres=points.tolist(), clips={})
        cuts = None
        for start in CLIPS:
            raw = f["tracks/track_0/data/raw_data"][start : start + 144, 0].astype("f")
            result, tmp = study(raw[..., 0] + 1j * raw[..., 1], e, points, params, cuts)
            if start == 16000:
                cuts = tmp
            results["clips"][str(start)] = result
            print(
                start,
                [
                    (mm, [np.round(v["accuracy"], 3).tolist() for v in z.values()])
                    for mm, z in result.items()
                ],
                flush=True,
            )
    (OUT / "matrix_offset.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
