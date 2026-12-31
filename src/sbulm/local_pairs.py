"""Time local collective Gibbs and single-site controls on the same finite law."""

import json, subprocess, ctypes as ct, tempfile
from pathlib import Path
import numpy as np
from .timed_moves import records, error, run, compile_sampler, OUT


def compile_pairs(tmp):
    path = Path(tmp) / "pairs.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    fn = ct.CDLL(str(path)).run_paths
    double = np.ctypeslib.ndpointer(float, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_int,
        np.ctypeslib.ndpointer(np.uint16, flags="C_CONTIGUOUS"),
        ct.c_int,
        double,
        ct.c_uint64,
        ct.c_int64,
        double,
        double,
    ]
    fn.restype = ct.c_int
    return fn


def sample(fn, b, mode, theta, seed, ms, steps=None):
    # Reuse input checks. The local kernel returns the number of pairs
    # in the diagnostic slot instead of a count of accepted proposals.
    q, info = run(fn, b, mode, theta, seed, ms, steps=steps)
    return q, info["steps"], info["ms"], round(info["accept"] * (info["steps"] - 1))


def fit(fn, rows):
    def loss(split, v, reps, offset):
        scores = []
        for i, r, b, q, s in rows:
            if r["split"] != split:
                continue
            for j in range(reps):
                a, *_ = sample(fn, b, 2, v, offset + i * 100 + j, 1)
                x = error(a, q, s)
                scores.append((x.mean() + x[-1]) / 2)
        return float(np.mean(scores))

    rng = np.random.default_rng(137)
    mu = np.array([0.0, 0.0, 5.0])
    sd = np.array([2.0, 1.0, 4.0])
    curve = []
    for epoch in range(5):
        v = np.vstack((mu, rng.normal(mu, sd, (13, 3))))
        train = [loss("train", a, 3, 1370000 + epoch * 50000) for a in v]
        elite = v[np.argsort(train)[:4]]
        mu = elite.mean(0)
        sd = elite.std(0).clip(0.1)
        curve.append(
            dict(
                coef=mu.tolist(), train_best=min(train), dev=loss("dev", mu, 8, 1450000)
            )
        )
        print(curve[-1], flush=True)
    return curve


def main():
    data = records()
    rng = np.random.default_rng(137)
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        old = compile_sampler(tmp)
        fn = compile_pairs(tmp)
        curve = fit(fn, data)
        v = min(curve, key=lambda x: x["dev"])["coef"]
        for i, r, b, q, s in data:
            if r["split"] != "test":
                continue
            for ms in (1, 4, None):
                d = {k: [] for k in ["previous", "single", "greedy", "learned"]}
                for j in range(8):
                    for k in rng.permutation(list(d)):
                        seed = 1137000 + 100 * i + j
                        steps = None if ms else 512
                        if k == "previous":
                            a, m = run(old, b, 3, v, seed, ms or 1, steps=steps)
                            count, elapsed, pairs = m["steps"], m["ms"], 0
                        else:
                            a, count, elapsed, pairs = sample(
                                fn,
                                b,
                                ["single", "greedy", "learned"].index(k),
                                v,
                                seed,
                                ms or 1,
                                steps,
                            )
                        z = error(a, q, s)
                        d[k].append([z.mean(), z[-1], count, elapsed, pairs])
                out.append(
                    dict(
                        index=i,
                        n=r["n"],
                        k=r["k"],
                        width=r["width"],
                        ms=ms,
                        methods={k: np.mean(x, 0).tolist() for k, x in d.items()},
                    )
                )
    (OUT / "local_pairs.json").write_text(
        json.dumps(
            dict(
                history=curve,
                coef=v,
                columns=["all", "endpoint", "sweeps", "ms", "pairs"],
                fixed_sweeps=512,
                repeats=8,
                rows=out,
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
