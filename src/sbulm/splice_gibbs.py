"""Checked binding and posterior summaries for discrete bridges."""

from pathlib import Path
import subprocess, ctypes as ct
import numpy as np
from .ultra_sr import assign


def build(tmp):
    so = Path(tmp) / "splice.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(so),
        ],
        check=True,
    )
    fn = ct.CDLL(str(so)).bridge
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int] * 3 + [
        ints,
        ints,
        ints,
        floats,
        ct.c_uint64,
        ct.c_int64,
        floats,
        ints,
        floats,
    ]
    fn.restype = ct.c_int
    return fn


class Bridge:
    def __init__(self, fn, b):
        self.fn = fn
        self.ptr, self.path, self.group = [
            np.ascontiguousarray(b[k], np.int32) for k in ("ptr", "paths", "group")
        ]
        self.n = len(self.ptr) - 1
        self.ng = len(b["src"])
        if (
            self.n < 1
            or self.ptr.ndim != 1
            or self.ptr[0] != 0
            or not (np.diff(self.ptr) > 0).all()
            or self.path.shape != (self.ptr[-1], 8)
            or self.group.shape != (len(self.path),)
            or self.path.min() < 0
            or self.path.max() > 10000000
            or self.group.min() < 0
            or self.group.max() >= self.ng
            or self.path[self.ptr[:-1]].any()
        ):
            raise ValueError("Invalid bank or missing private null")
        self.capacity = int(self.path.max()) + 1

    def sample(self, w, seed, budget):
        w = np.ascontiguousarray(w, float)
        if (
            w.shape != self.group.shape
            or not np.isfinite(w).all()
            or w.min() <= 0
            or not budget
        ):
            raise ValueError("Expected positive finite weights and nonzero budget")
        q = np.zeros(self.ng)
        idx = np.empty(self.n, np.int32)
        elapsed = np.zeros(1)
        count = self.fn(
            self.n,
            self.capacity,
            self.ng,
            self.ptr,
            self.path,
            self.group,
            w,
            seed,
            int(budget),
            q,
            idx,
            elapsed,
        )
        if count < 1:
            raise RuntimeError("Insufficient budget")
        return q / count, idx, count, float(elapsed[0])


def independent(b, w):
    ptr = b["ptr"]
    z = np.add.reduceat(w, ptr[:-1])
    return np.bincount(
        b["group"], weights=w / z[b["src"][b["group"]]], minlength=len(b["src"])
    )


def decode(b, q, cut=None):
    n = len(b["ptr"]) - 1
    i, j = b["src"][n:], b["dest"][n:]
    gain = q[n:] - (q[i] if cut is None else cut)
    return assign(n, int(b["off"][-1] - b["off"][-2]), i, j, gain)


def brier(b, q):
    y = b["y"][:, -1]
    return 1 + (q @ q - 2 * q[b["dest"] == y[b["src"]]].sum()) / len(y)


def report(b, q):
    y = b["y"][:, -1]
    n = len(y)
    pos = b["dest"] >= 0
    true = y > -1
    good = (b["dest"] == y[b["src"]]) & pos
    old = np.full(n, -1)
    phy = b["physical"]
    old[b["src"][phy]] = b["dest"][phy]

    def metrics(a):
        hit = (a == y) & true
        changed = a != old
        return dict(
            correct=int(hit.sum()),
            links=int((a >= 0).sum()),
            gain=int((hit & changed).sum()),
            lost=int((true & (y == old) & changed).sum()),
        )

    return dict(
        brier=brier(b, q),
        tp=float(q[good].sum()),
        pred=float(q[pos].sum()),
        hard=metrics(decode(b, q)),
        low=metrics(decode(b, q, 0.25)),
        entropy=float(-(q * np.log(q.clip(1e-15))).sum() / n),
    )
