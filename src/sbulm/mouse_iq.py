"""Sparse IQ replay of ULMShare (Rauby et al., CC BY 4.0). See README."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request

import numpy as np
from scipy.sparse import csr_matrix
from scipy.ndimage import maximum_filter
from scipy.spatial.distance import cdist
import sys

SIZES = {10: 173602218120, 11: 178875015911}
BLOCK = 4 * 1024**2


class RangeReader:
    def __init__(self, path, mouse):
        self.size = SIZES[mouse]
        self.url = (
            "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/"
            f"ulmshare/data/mouse_{mouse}_acquisition_1_zea.hdf5"
        )
        self.pos = 0
        self.path = Path(path)
        self.path.mkdir(exist_ok=True, parents=True)

    def chunk(self, i):
        lo, hi = i * BLOCK, min(self.size, (i + 1) * BLOCK)
        p = self.path / f"flow-{i}.bin"
        if not p.exists() or p.stat().st_size != hi - lo:
            for n in range(3):
                try:
                    req = urllib.request.Request(
                        self.url, headers={"Range": f"bytes={lo}-{hi-1}"}
                    )
                    with urllib.request.urlopen(req, timeout=70) as stream:
                        if (
                            stream.headers.get("Content-Range")
                            != f"bytes {lo}-{hi-1}/{self.size}"
                        ):
                            raise ValueError("Unexpected server range")
                        b = stream.read(hi - lo)
                        if len(b) != hi - lo:
                            raise ValueError("Short download")
                    p.write_bytes(b)
                    break
                except Exception:
                    if n == 2:
                        raise
                    time.sleep(2)
        return p

    def warm(self, start, end):
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(self.chunk, range(start // BLOCK, (end - 1) // BLOCK + 1)))

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n):
        out = []
        end = min(self.pos + n, self.size)
        while self.pos < end:
            i, off = divmod(self.pos, BLOCK)
            count = min(BLOCK - off, end - self.pos)
            with self.chunk(i).open("rb") as f:
                f.seek(off)
                out.append(f.read(count))
            self.pos += count
        return b"".join(out)

    def flush(self):
        pass


def beamform(t, ex, n=96):
    s = t["scan"]
    fc = s["center_frequency"][()]
    c = s["sound_speed"][()]
    assert np.isclose(s["sampling_frequency"][()], fc) and np.isclose(
        s["demodulation_frequency"][()], fc
    )
    angles = s["polar_angles"][:]
    ids = np.argsort(abs(angles))[:3]
    raw = t["data/raw_data"][:n]
    z, x = np.mgrid[0.003:0.013:0.00005, -0.005:0.005:0.00005]
    out = np.zeros((*x.shape, n), np.complex64)
    for k in ids:
        a = angles[k]
        iq = raw[:, k, :, :, 0].astype("f") + 1j * raw[:, k, :, :, 1]
        q = np.ascontiguousarray(iq.reshape(n, -1).T)
        # Plane wave origin set by the earliest transmitting element.
        for start in range(0, len(z), 16):
            sl = slice(start, start + 16)
            xx, zz = x[sl].reshape(-1, 1), z[sl].reshape(-1, 1)
            tx = xx * np.sin(a) + zz * np.cos(a) - np.min(ex * np.sin(a))
            dx = xx - ex
            tau = (tx + np.hypot(dx, zz)) / c
            u = (tau - s["initial_times"][k]) * fc
            j = np.floor(u).astype(int)
            assert j.min() >= 0 and j.max() + 1 < iq.shape[1]
            phase = np.exp(2j * np.pi * u)
            ap = np.clip(1 - abs(dx) * 2.5 / zz, 0, 1)
            w = phase * ap / ap.sum(1, keepdims=True)
            row, col = np.where(ap > 0)
            for offset, f in enumerate((1 - (u - j), u - j)):
                m = csr_matrix(
                    ((w * f)[row, col], (row, (j[row, col] + offset) * len(ex) + col)),
                    shape=(len(xx), len(q)),
                    dtype=np.complex64,
                )
                out[sl] += (m @ q).reshape(out[sl].shape) / len(ids)
    return out * np.exp(-4j * np.pi * z * fc / c)[..., None]


def track(movie, rank=3):
    # Filter each acquisition independently. All linking decisions use envelope only.
    a = movie.reshape(-1, movie.shape[-1])
    v = np.linalg.eigh(a.conj().T @ a)[1][:, -rank:]
    iq = (a - a @ v @ v.conj().T).reshape(movie.shape)
    mag = abs(iq)
    floor = np.median(mag, axis=(1, 2))[:, None]
    tracks = []
    prev = np.empty((0, 2))
    link = []
    for t, b in enumerate(mag.transpose(2, 0, 1)):
        pts = np.argwhere((maximum_filter(b, 7) == b) & (b > 4 * floor))
        pts = pts[(pts.min(1) > 3) & (pts.max(1) < 196)]
        d = cdist(pts, prev)
        new = []
        for i, p in enumerate(pts):
            candidates = np.where(d[i] <= 2)[0]
            if len(candidates) == 1 and (d[:, candidates[0]] <= 2).sum() == 1:
                k = link[candidates[0]]
            else:
                k = len(tracks)
                tracks.append([])
            tracks[k].append(iq[tuple(p) + (t,)])
            new.append(k)
        prev, link = pts, new
    return [np.asarray(u) for u in tracks if len(u) >= 3]


def read(mouse, base):
    import h5py, hdf5plugin

    folder = base / f"cache{mouse}"
    r = RangeReader(folder, mouse)
    with h5py.File(r) as f:
        t = f["tracks/track_0"]
        a = t["data/raw_data"]
        off = a.id.get_chunk_info_by_coord((95, 0, 0, 0, 0))
        r.warm(0, off.byte_offset + off.size)
        return beamform(t, f["probe/probe_geometry"][:, 0])


if __name__ == "__main__":
    base = Path(sys.argv[1])
    for mouse in [10, 11]:
        movie = read(mouse, base)
        np.save(base / f"iq{mouse}.npy", movie)
        print(mouse, movie.shape, len(track(movie)))
