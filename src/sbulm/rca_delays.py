"""Pointwise coherence vs delay on a matrix phantom and an RCA timing design."""

import json, sys, csv
import numpy as np
from .matrix_events import split, focus, PhantomReader, STARTS
from .retention_law import read, OUT

LAGS = np.array([0, 1, 2, 4, 8, 16, 32])
DELAYS = [250, 500, 1000, 2000, 4000, 8000]


def coherence(a, b, h):
    u, v = a[..., : a.shape[-1] - h], b[..., h:]
    num = np.sum(v * u.conj(), -1)
    return num / np.maximum(
        1e-28, np.sqrt(np.sum(abs(u) ** 2, -1) * np.sum(abs(v) ** 2, -1))
    )


def schedule(seed=131):
    # Planning table only. Each 20 ms cycle holds a single pair.
    # The first event changes orientation. No intervening pulses.
    rng = np.random.default_rng(seed)
    rows = []
    for block in range(10):
        treatments = [(lag, o) for lag in DELAYS for o in ["RC", "CR"]]
        rng.shuffle(treatments)
        for lag, o in treatments:
            for frame in range(13):
                start = len(rows) * 20000
                rows.append((block, len(rows) // 13, frame, o, lag, start, start + lag))
    return rows


def run(root):
    import h5py, hdf5plugin

    point = np.array(read("matrix_offset")["centres"])
    with h5py.File(PhantomReader(root), "r") as f:
        e = f["probe/probe_geometry"][()].astype(float)
        a = split(e)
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
        gain = s["tgc_gain_curve"][()].reshape(-1)
        dt = s["time_to_next_transmit"][()].ravel()
        assert all(
            np.allclose(dt[start : start + 143], 0.00025, rtol=1e-5) for start in STARTS
        )
        data = []
        for start in STARTS:
            raw = f["tracks/track_0/data/raw_data"][start : start + 144, 0].astype("f")
            z = raw[..., 0] + 1j * raw[..., 1]
            u = focus(point, e, c, fc, t0, origin, gain, z - z.mean(0))
            data.append([u[:, mask].mean(1) for mask in [a, ~a]])
    x, y = np.array(data, dtype=complex).transpose(1, 0, 2, 3)

    def corr(x, y):
        return np.stack([coherence(x, y, h) for h in LAGS], axis=-1)

    r = corr(x, y)
    # Phase fitted on three earlier contrast windows at each site and lag.
    phase = np.angle(r[2:5].mean(0))
    evaluation = r[5:7]
    crossed = corr(x[5:7], y[5:7][::-1])
    result = {"lag_ms": (LAGS * 0.25).tolist(), "starts": list(STARTS), "stations": {}}
    for name, array in [
        ("baseline", abs(r[:2])),
        ("contrast", abs(evaluation)),
        ("real", evaluation.real),
        ("corrected", (evaluation * np.exp(-1j * phase)).real),
        ("unpaired", abs(crossed)),
    ]:
        result["stations"][name] = array.tolist()
        result[name] = np.median(array, axis=(0, 1)).tolist()
        result[name + "_by_tube"] = np.median(
            array.reshape(2, 2, 48, -1), axis=(0, 2)
        ).tolist()
        print(name, np.round(result[name], 3), flush=True)
    (OUT / "rca_delays.json").write_text(json.dumps(result) + "\n")
    with (OUT / "rca_pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "block",
                "burst",
                "frame",
                "transmit_order",
                "lag_us",
                "first_us",
                "second_us",
            ]
        )
        writer.writerows(schedule())


if __name__ == "__main__":
    run(sys.argv[1])
