"""Ambiguity-directed path averaging on native IQ. Requires a C++17 compiler."""

import ctypes as ct, subprocess, tempfile, time, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .path_identity import (
    sample,
    measured,
    learn,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    encode,
    matrix,
    mode,
    OUT,
)
from .feasible_sets import features


def compile_pass(folder):
    lib = Path(folder) / "path_pass.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("path_pass.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib)).accumulate_paths
    arg = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        arg(np.int32),
        arg(np.float64),
        arg(np.int32),
        arg(np.float64),
    ]
    fn.restype = ct.c_int
    return fn


def estimate(fn, z, s, mask):
    n = len(z)
    # Detection indices need not be sorted by time. Verify acyclicity of the graph.
    if (
        z.shape != (n, n + 1)
        or mask.shape != (2, n)
        or not len(s)
        or s.shape != (len(s), n)
        or np.any(z[:, -1] != 0)
    ):
        raise ValueError("invalid input")
    if np.isfinite(np.tril(z[:, :n])[np.tril_indices(n)]).any():
        graph = np.isfinite(z[:, :n])
        left = graph.sum(0)
        stack = list(np.flatnonzero(left == 0))
        for i in stack:
            for j in np.flatnonzero(graph[i]):
                left[j] -= 1
                if not left[j]:
                    stack.append(j)
        if len(stack) != n:
            raise ValueError("cycle")
    out = np.zeros((n, n))
    if fn(
        n,
        len(s),
        np.ascontiguousarray(s, np.int32),
        np.ascontiguousarray(z, float),
        np.ascontiguousarray(mask, np.int32),
        out,
    ):
        raise ValueError("invalid cover")
    return out


@torch.no_grad()
def choose(z, model, method, seed):
    n = len(z)
    if method in ("Raw", "Full"):
        return np.full((2, n), method == "Full")
    if method == "Gini":
        # Separate row/column ambiguity before enforcing the exclusion constraint.
        i, j = np.where(np.isfinite(z[:, :-1]))
        w = np.exp(z[i, j])
        score = np.stack(
            [
                1
                - (1 + np.bincount(k, w * w, minlength=n))
                / (1 + np.bincount(k, w, minlength=n)) ** 2
                for k in (i, j)
            ]
        )
    elif method == "Random":
        score = np.random.default_rng(seed).random((2, n))
    else:
        rev = np.column_stack([z[:, :-1].T, z[:, -1]])
        score = model(torch.cat([features(z), features(rev)])).numpy().reshape(2, n)
    k = round(n / 3)
    mask = np.zeros((2, n), bool)
    np.put_along_axis(mask, np.argsort(-score, axis=1)[:, :k], True, axis=1)
    return mask


def benchmark(fn, z, t, net, model, seed):
    n = len(z)
    far = t[None, :] - t[:, None] >= 8
    start = mode(z)
    refs = []
    for j, x in enumerate([start, np.full(n, n)]):
        s = sample(net, model, z, x, seed + j, j, 131072, 256, 32768)
        refs.append(estimate(fn, z, s, choose(z, model, "Raw", 0)))
    ref = np.mean(refs, axis=0)
    loss = lambda x: float((x * x).sum() / n)
    data = dict(n=n, gap=loss((refs[0] - refs[1])[far]))
    arms = ["Raw", "Random", "Sparse", "Gini", "Full"]
    for r in range(6):
        tick = time.process_time()
        s = sample(net, model, z, start, seed + 20 + r, 1, 14336, 128)
        common = 1000 * (time.process_time() - tick)
        for name in arms[r % 5 :] + arms[: r % 5]:
            tick = time.process_time()
            a = estimate(fn, z, s, choose(z, model, name, seed + 456))
            elapsed = 1000 * (time.process_time() - tick)
            data.setdefault(name, []).append(
                [common, elapsed, loss(a - ref), loss((a - ref)[far])]
            )
        tick = time.process_time()
        s = sample(net, model, z, start, seed + 20 + r, 1, 16000, 128)
        extended = 1000 * (time.process_time() - tick)
        tick = time.process_time()
        a = estimate(fn, z, s, choose(z, model, "Raw", 0))
        data.setdefault("Extended", []).append(
            [
                extended,
                1000 * (time.process_time() - tick),
                loss(a - ref),
                loss((a - ref)[far]),
            ]
        )
    return data


def run(root, detector, event, net, rows):
    model = learn([r for r in rows if r[0] == 10])
    records = []
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_pass(folder)
        for mouse in [11, 12]:
            for k, case in measured(root, mouse, detector):
                g, _, _ = encode(event, case)
                r = benchmark(
                    fn, matrix(g), case[1][0], net, model, mouse * 100000 + k * 100
                )
                records.append(dict(mouse=mouse, tile=k, **r))
                print(mouse, k, np.mean(r["Sparse"], 0), flush=True)
    (OUT / "sparse_identity.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (name, c) in enumerate(
        zip(
            ["Raw", "Random", "Sparse", "Gini", "Full", "Extended"],
            ["#657a99", "#b97a4e", "#007964", "#915299", "#363a56", "#5397b4"],
        )
    ):
        for b, k, title in zip(
            ax, [2, 3, 1], ["All pairs", "At least eight frames", "Total CPU (ms)"]
        ):
            vals = [
                (
                    np.array([r[name] for r in records if r["mouse"] == m])[
                        :, :, :2
                    ].sum(-1)
                    if k == 1
                    else np.array([r[name] for r in records if r["mouse"] == m])[
                        :, :, k
                    ]
                )
                for m in [11, 12]
            ]
            b.bar(
                np.arange(2) + 0.135 * (j - 2.5),
                [(np.median if k == 1 else np.mean)(v) for v in vals],
                0.13,
                color=c,
                label=name,
            )
            b.set(xticks=[0, 1], xticklabels=["Mouse 11", "Mouse 12"], title=title)
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False
    )
    fig.savefig(OUT / "sparse_identity.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
