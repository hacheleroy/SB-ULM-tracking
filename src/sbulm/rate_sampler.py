"""Whole-path Gibbs for the seven-node quadrature."""

import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np


def build(folder):
    so = Path(folder) / "rate.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_name("rate_gibbs.cpp")),
            "-o",
            str(so),
        ],
        check=True,
    )
    return so


def bind(so):
    fn = ct.CDLL(str(so)).draw
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int] * 3 + [d, i, d, ct.c_uint64, ct.c_int, ct.c_int, d, d]
    fn.restype = ct.c_int
    return fn


def sample(fn, law, seed, sweeps=64, burn=16, velocity=False):
    w, ids, p = law
    n, m = w.shape
    if not (
        n
        and m
        and 0 <= burn < sweeps
        and p.shape == ids.shape == (n, m, 8, 3)
        and ids.dtype.kind in "iu"
        and ids.min() >= 0
        and ids.max() < 100000
        and np.isfinite(w).all()
        and (w >= 0).all()
        and (w.sum(1) > 0).all()
        and np.isfinite(p).all()
        and (p >= 0).all()
        and (p.sum(-1) < 1).all()
        and not np.any(p[ids == 0])
    ):
        raise ValueError("invalid path distribution")
    k = int(ids.max()) + 1
    buf = np.zeros((2, n, k))
    vel = np.zeros((n, m))
    if fn(
        n,
        m,
        k,
        np.ascontiguousarray(w, float),
        np.ascontiguousarray(ids, np.int32),
        np.ascontiguousarray(p, float),
        seed,
        sweeps,
        burn,
        buf,
        vel,
    ):
        raise ArithmeticError("invalid normalizer")
    return (vel if velocity else buf[1]) / (sweeps - burn)
