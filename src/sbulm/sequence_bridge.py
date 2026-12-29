"""Joint identity sampling across repeated disappearances in a learned Gaussian bridge."""

import ctypes as ct
import json, tempfile, subprocess, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from .missing_bridge import learn, future, match, simulate, hide, OUT


def fit():
    # The first step has no incoming velocity. Fit its conditional law separately.
    pairs = []
    for n in (8, 16):
        for j in range(32):
            y, labels = simulate(n, 128, 70000 + 100 * n + j)
            pairs.append(np.stack([y[0], y[1, labels[1].argsort()]]).reshape(2, -1))
    u, v = np.concatenate(pairs, 1)
    a = u @ v / (u @ u)
    return np.r_[learn(), a, 0.5 / np.mean((v - a * u) ** 2)]


def integrated(params):
    terms = []
    for d in (1, 2, 3):
        M, K = future(params[:3], d)
        J = np.linalg.inv(K[-2:, -2:])
        terms.append(np.r_[M[-2:].ravel(), J[0, 0] / 2, J[0, 1], J[1, 1] / 2])
    return np.stack(terms)


def compile_draw(folder):
    lib = Path(folder) / "sequence.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    f = ct.CDLL(str(lib)).draw
    arr = lambda x: np.ctypeslib.ndpointer(dtype=x, flags="C_CONTIGUOUS")
    i = ct.c_int
    f.argtypes = [
        arr(float),
        arr(np.int32),
        arr(np.int32),
        arr(float),
        arr(float),
        i,
        i,
        arr(np.int32),
        i,
        i,
        i,
        ct.c_uint,
        arr(np.int32),
    ]
    f.restype = None
    return f


def compress(obs):
    # A missing slot persists over one gap. Tracklet ordering uses observations only.
    y = np.array(obs, dtype=float, order="C", copy=True)
    missing = np.isnan(y[..., 0]).sum(1)
    t = []
    gap = []
    k = 0
    while k < len(y):
        t.append(k)
        if not missing[k]:
            gap.append(0)
            k += 1
            continue
        r = k
        while r < len(y) and missing[r]:
            if missing[r] != missing[k]:
                raise ValueError("changing gap size")
            v = y[r, np.isfinite(y[r, :, 0])]
            if r > k:
                v = v[match(y[r - 1, : len(v)], v)]
            y[r] = np.nan
            y[r, : len(v)] = v
            r += 1
        if k < 2 or r + 1 >= len(y) or r - k > 3 or any(gap[-2:]):
            raise ValueError("unsupported gap")
        gap.append(r - k)
        k = r
    if len(t) < 2 or gap[-1] or gap[-2]:
        raise ValueError("missing flank")
    return y, np.array(t, np.int32), np.array(gap, np.int32)


def sample(f, obs, params, seed, chains=10, burn=1200, keep=400, thin=3):
    y, t, gap = compress(obs)
    T, n = len(t), y.shape[1]
    if n % 2 or n < 2 or y.shape[2:] != (2,) or min(chains, keep, thin) < 1 or burn < 0:
        raise ValueError("bad dimensions")
    out = np.empty((chains, keep, T, n), np.int32)
    co = integrated(params)
    for c in range(chains):
        rng = np.random.default_rng(seed + c)
        h = np.zeros((T, n), np.int32)
        h[0] = np.arange(n)
        for k in range(1, T):
            a = y[t[k] - 1, h[k - 1]]
            cost = cdist(a, y[t[k]]) ** 2
            cost = np.nan_to_num(cost, nan=0.0)
            h[k] = linear_sum_assignment(
                cost + (c % 3) * 0.004 * rng.gumbel(size=cost.shape)
            )[1]
        f(y, t, gap, params, co, T, n, h, burn, thin, keep, seed + 100 + c, out[c])
    return t, gap, out


def marg(x, n):
    return np.bincount((x + np.arange(n) * n).ravel(), minlength=n * n).reshape(
        n, n
    ) / len(x)


def evaluate(f, p, n, seed, refs):
    y, ids = simulate(n, 128, seed)
    mask = hide(ids, seed + 10000)
    start = time.perf_counter()
    t, gap, draws = sample(f, np.where(mask[..., None], np.nan, y), p, seed * 10)
    elapsed = time.perf_counter() - start
    x = draws.reshape(-1, len(t), n)
    prev = 0
    prod = np.eye(n)
    rows = []
    for j, k in enumerate(np.flatnonzero(gap)):
        r = int(t[k + 1])
        l = int(t[k - 1])
        ref = refs[(seed, r)]
        ix = np.flatnonzero(mask[r - 1, ids[r - 1].argsort()[ids[r]]])
        assert ix.tolist() == ref["indices"]
        truth = ids[r, ix]
        before = ids[l].argsort()[truth]
        z = x[:, k + 1].argsort(1)
        P = marg(z, n)
        local = marg(np.take_along_axis(x[:, k - 1], z, 1), n)
        # Recombine independent segments of these same draws, retaining within-segment dependence.
        prod = marg(np.take_along_axis(x[:, prev], z, 1), n) @ prod
        prev = k + 1
        brier = lambda a, b: float(((a[ix] - np.eye(n)[b]) ** 2).sum(1).mean())
        A, B = np.split(z, 2)
        rows.append(
            dict(
                frame=r,
                previous=ref["methods"]["Previous"]["global_brier"],
                block=ref["methods"]["Bridge"]["global_brier"],
                product=brier(prod, truth),
                joint=brier(P, truth),
                local=brier(local, before),
                top=float((P[ix].argmax(1) == truth).mean()),
                split=float(abs(marg(A, n) - marg(B, n))[ix].sum(1).mean() / 2),
                ids=truth.tolist(),
                prob=P[ix].round(5).tolist(),
            )
        )
    return dict(n=n, seed=seed, seconds=elapsed, returns=rows)


def plot(data):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained", sharey=True)
    for a, n in zip(ax, (8, 16)):
        movies = [m for m in data["movies"] if m["n"] == n]
        for tag, label, color, style in zip(
            ["previous", "block", "product", "joint"],
            ["Interpolation", "Local bridge", "Recombined", "Joint bridge"],
            ["#8595ac", "#b66a36", "#6255ae", "#007768"],
            ["-", "-", "--", "-"],
        ):
            s = np.array([[r[tag] for r in m["returns"]] for m in movies])
            a.plot(
                np.arange(1, 22),
                s.mean(0),
                style,
                label=label,
                color=color,
                lw=2.2 if tag == "joint" else 1.6,
                zorder=4 if tag == "product" else 3,
            )
        a.set(
            title=f"{n} bubbles",
            xlabel="Gap number",
            xticks=[1, 5, 10, 15, 21],
            ylim=(0, 1.22),
        )
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("First-frame identity Brier at return")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "sequence_bridge.png", dpi=165)


def run():
    refs = {
        (r["seed"], r["right"]): r
        for r in json.loads((OUT / "missing_bridge.json").read_text())["rows"]
    }
    p = fit()
    data = dict(parameters=p.tolist(), movies=[])
    with tempfile.TemporaryDirectory() as d:
        f = compile_draw(d)
        for seed in sorted(set(k[0] for k in refs)):
            n = (seed - 80000) // 100
            m = evaluate(f, p, n, seed, refs)
            data["movies"].append(m)
            print(
                seed,
                m["seconds"],
                [
                    round(np.mean([r[k] for r in m["returns"]]), 4)
                    for k in (
                        "previous",
                        "block",
                        "product",
                        "joint",
                        "local",
                        "top",
                        "split",
                    )
                ],
                flush=True,
            )
    (OUT / "sequence_bridge.json").write_text(json.dumps(data, allow_nan=False))
    plot(data)


if __name__ == "__main__":
    run()
