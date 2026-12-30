"""Separate transmit views of the same 96 ULMShare frames."""

from pathlib import Path
import sys, json
import numpy as np
from . import mouse_iq as mi, residual_bridge as rb
from .gap_transfer import acquire


def extract(root, code):
    import h5py, hdf5plugin

    suffix = rb.IDS.get(code, code)
    reader = mi.RangeReader(root / f"cache{suffix}", 10)
    sizes = {
        **mi.SIZES,
        12: 178547026909,
        **rb.jb.pr.SIZES,
        **rb.jb.NEW,
        **rb.FRESH,
        25: 176118035336,
    }
    reader.size = sizes[code]
    ref = "15_acquisition_2" if code == 25 else f"{code}_acquisition_1"
    reader.url = reader.url.replace("10_acquisition_1", ref)
    with h5py.File(reader) as f:
        t = f["tracks/track_0"]
        a = t["data/raw_data"]
        angles = t["scan/polar_angles"][:]
        geometry = f["probe/probe_geometry"][:]
        central = np.argsort(abs(angles))[:3]
        indices = np.r_[central, np.argmin(angles), np.argmax(angles)]
        raw = a[:96]
        probe = geometry[:, 0]
        views = []
        for k in indices:
            scan = {
                key: t["scan"][key]
                for key in (
                    "center_frequency",
                    "sound_speed",
                    "sampling_frequency",
                    "demodulation_frequency",
                )
            }
            scan.update(
                polar_angles=angles[k : k + 1],
                initial_times=t["scan/initial_times"][k : k + 1],
            )
            view = mi.beamform(
                {"scan": scan, "data/raw_data": raw[:, k : k + 1]}, probe
            )
            views.append(view.astype("complex64"))
        ref = np.load(root / f"iq{suffix}.npy")
        error = np.linalg.norm(np.mean(views[:3], 0) - ref) / np.linalg.norm(ref)
        if error > 1.0e-5:
            raise ValueError("Compounding check failed")
        return np.stack(views), dict(
            shape=list(a.shape),
            selected=indices.tolist(),
            angles_deg=np.rad2deg(angles[indices]).tolist(),
            aperture_m=np.ptp(geometry, axis=0).tolist(),
            relative_error=float(error),
        )


def cache(root, folder):
    acquire(root)
    folder.mkdir(parents=True, exist_ok=True)
    for code in [10, 11, 12, *rb.TEST]:
        name = folder / f"views{code}.npz"
        if not name.exists():
            data, meta = extract(root, code)
            tmp = name.with_suffix(".partial.npz")
            np.savez(tmp, iq=data, meta=json.dumps(meta))
            tmp.replace(name)
            print(code, meta, flush=True)


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
