"""Learn an autoregressive proposal by minimizing finite-time marginal error."""

import ctypes as ct
import json, subprocess, tempfile
from pathlib import Path
import numpy as np
from .crowded_paths import conflicts, M, OUT
from .retention_law import read


def compile_sampler(folder):
    path = Path(folder) / "moves.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("frontier_moves.cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    fn = ct.CDLL(str(path)).run_paths
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_int,
        np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
        ct.c_int,
        doubles,
        ct.c_uint64,
        ct.c_int64,
        doubles,
        doubles,
    ]
    fn.restype = ct.c_int
    return fn


def run(fn, b, mode, theta, seed, ms, *, steps=None):
    n = len(b)
    if (
        mode not in range(4)
        or not 0 < n <= 32
        or ms <= 0
        or steps is not None
        and not 2 <= steps <= 10000000
    ):
        raise ValueError("invalid sampler configuration")
    if b.shape != (n, 8, n) or np.any(b & 1) or np.any(b[:, 0]) or np.any(b > 255):
        raise ValueError("requires eight choices with unrestricted first atom")
    theta = np.ascontiguousarray(theta, dtype=float)
    if theta.shape != (3,) or not np.all(np.isfinite(theta)):
        raise ValueError("invalid parameters")
    out = np.zeros((n, M))
    info = np.zeros(2)
    steps = fn(
        n,
        b,
        mode,
        theta,
        int(seed),
        int(ms * 1e6) if steps is None else -int(steps),
        out,
        info,
    )
    if steps <= 1:
        raise RuntimeError("increase time budget")
    return out / steps, dict(
        steps=steps, ms=info[1], accept=None if mode == 3 else info[0] / (steps - 1)
    )


def records():
    result = []
    for i, r in enumerate(read("frontier_study")):
        if "reference" not in r:
            continue
        p = np.array(r["paths"])
        q = np.array(r["reference"])
        same = p[:, :, None, :] == p[:, None, :, :]
        result.append((i, r, conflicts(p), q, same))
    return result


def error(q, ref, same):
    delta = q - ref
    return np.einsum("ij,ik,ijkt->t", delta, delta, same.astype(float)) / len(q)


def cost(fn, rows, theta, reps, ms, seed):
    vals = []
    for i, r, b, q, same in rows:
        for j in range(reps):
            approx, _ = run(fn, b, 2, theta, seed + i * 100 + j, ms)
            v = error(approx, q, same)
            vals.append((v.mean() + v[-1]) / 2)
    return float(np.mean(vals))


def fit(fn, rows):
    # Cross entropy search on timed runs. Exact references never enter
    # feature extraction. The validation recording chooses one checkpoint.
    train = [r for r in rows if r[1]["split"] == "train"]
    dev = [r for r in rows if r[1]["split"] == "dev"]
    rng = np.random.default_rng(136)
    mu = np.array([1.0, 0.0, 0.0])
    sigma = np.array([0.6, 1.0, 1.0])
    trail = []
    for epoch in range(5):
        pool = np.vstack([mu, rng.normal(mu, sigma, (11, 3))]).clip(-3, 3)
        costs = [cost(fn, train, v, 2, 1, 136000 + 10000 * epoch) for v in pool]
        elite = pool[np.argsort(costs)[:4]]
        mu = elite.mean(0)
        sigma = np.maximum(0.06, elite.std(0))
        val = cost(fn, dev, mu, 6, 1, 900000)
        trail.append(dict(coef=mu.tolist(), dev=val, train=min(costs)))
        print(epoch, mu, val, flush=True)
    return trail


def bench(fn, rows, theta, fixed=False):
    rng = np.random.default_rng(136)
    names = {
        "uniform": (0, [0, 0, 0]),
        "static": (1, [1, 0, 0]),
        "adaptive": (2, [1, 0, 0]),
        "learned": (2, theta),
        "gibbs": (3, [0, 0, 0]),
    }
    result = []
    for i, r, b, q, same in rows:
        if r["split"] != "test":
            continue
        for budget in ([1] if fixed else [1, 4]):
            metrics = {name: [] for name in names}
            for rep in range(8):
                for name in rng.permutation(list(names)):
                    mode, v = names[name]
                    u, meta = run(
                        fn,
                        b,
                        mode,
                        v,
                        (700000 if fixed else 500000) + i * 100 + rep,
                        budget,
                        steps=512 if fixed else None,
                    )
                    se = error(u, q, same)
                    metrics[name].append(
                        [
                            se.mean(),
                            se[-1],
                            meta["steps"],
                            meta["ms"],
                            meta["accept"] or 0.0,
                        ]
                    )
            result.append(
                dict(
                    index=i,
                    n=r["n"],
                    width=r["width"],
                    movie=r["k"],
                    ms=None if fixed else budget,
                    methods={k: np.mean(v, 0).tolist() for k, v in metrics.items()},
                )
            )
    return result


def main():
    data = records()
    with tempfile.TemporaryDirectory() as tmp:
        fn = compile_sampler(tmp)
        trail = fit(fn, data)
        theta = min(trail, key=lambda r: r["dev"])["coef"]
        rows = bench(fn, data, theta)
    (OUT / "timed_moves.json").write_text(
        json.dumps(
            dict(
                coef=theta,
                history=trail,
                columns=[
                    "all",
                    "endpoint",
                    "steps",
                    "used_ms",
                    "acceptance_except_gibbs",
                ],
                rows=rows,
            )
        )
        + "\n"
    )


def fixed_steps():
    data = records()
    theta = read("timed_moves")["coef"]
    with tempfile.TemporaryDirectory() as tmp:
        rows = bench(compile_sampler(tmp), data, theta, True)
    (OUT / "fixed_moves.json").write_text(
        json.dumps(dict(coef=theta, steps=512, rows=rows)) + "\n"
    )


if __name__ == "__main__":
    import sys

    if "--fixed" in sys.argv:
        fixed_steps()
    else:
        main()
