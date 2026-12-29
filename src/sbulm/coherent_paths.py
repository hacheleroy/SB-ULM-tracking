"""Whole-path association with empirical phase transitions from ULMShare IQ."""

import ctypes as ct
import sys, json, tempfile
from pathlib import Path
import numpy as np
from scipy.special import i0e
import matplotlib.pyplot as plt
from .mouse_iq import track
from .sequence_bridge import (
    compress,
    fit,
    compile_draw,
    sample,
    marg,
    simulate,
    hide,
    OUT,
)

NOISE = 0.22


def phase_series(pool, T, n, rng):
    # Preserve increments inside a measured tracklet. Rotate each snippet to join
    # its first phase to the preceding endpoint. Absolute phases are simulated.
    out = np.empty((T, n))
    for j in range(n):
        seq = [rng.uniform(-np.pi, np.pi)]
        while len(seq) < T:
            z = pool[rng.integers(len(pool))]
            seq.extend(seq[-1] + np.angle(z[1:] * z[0].conj()))
        out[:, j] = seq[:T]
    return out + rng.normal(0, NOISE, size=out.shape)


def learn_phase(pool):
    u = phase_series(pool, 128, 512, np.random.default_rng(591))
    # MLE of a von Mises transition per elapsed time, relative to uniform phase.
    from scipy.special import i1e
    from scipy.optimize import brentq

    params = []
    for d in range(1, 5):
        z = np.exp(1j * (u[d:] - u[:-d])).mean()
        k = brentq(lambda x: i1e(x) / i0e(x) - abs(z), 0.0, 1000.0)
        params.append([float(np.angle(z)), float(k)])
    return np.array(params)


def table(obs, phase, params):
    y, t, gaps = compress(obs)
    n = obs.shape[1]
    result = np.zeros((len(t), 2, n, n))
    aligned = np.zeros_like(phase)
    # Recover the tracklet order assigned by the position-only compression.
    for j in range(len(y)):
        visible = np.isfinite(y[j, :, 0])
        idx = np.where(visible)[0]
        if len(idx):
            orig = np.nan_to_num(
                ((y[j, idx, None] - obs[j, None]) ** 2).sum(-1), nan=np.inf
            ).argmin(1)
            aligned[j, idx] = phase[j, orig]

    def logratio(a, b):
        mu, k = params[b - a - 1]
        delta = aligned[b, None, :] - aligned[a, :, None]
        return k * np.cos(delta - mu) - np.log(i0e(k)) - k

    for j in range(1, len(t)):
        result[j, 0] = logratio(t[j] - 1, t[j])
        if gaps[j]:
            result[j, 1] = logratio(t[j] - 1, t[j + 1])
    return result


def with_iq(f, L, folder):
    h = ct.CDLL(str(Path(folder) / "sequence.so")).draw_iq
    h.argtypes = f.argtypes + [
        np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
    ]
    h.restype = None

    def call(*args):
        T, n = args[5:7]
        if L.shape != (T, 2, n, n) or not np.isfinite(L).all():
            raise ValueError("invalid links")
        h(*args, L)

    return call


def crossings(y, ids, mask):
    # For evaluation only. Distinct near lateral order reversals separated by >=3 frames.
    T, n = ids.shape
    x = y[np.arange(T)[:, None], ids.argsort(1)]
    vis = ~np.take_along_axis(mask, ids.argsort(1), axis=1)
    delta = x[:, :, None] - x[:, None]
    pairs = vis[:, :, None] & vis[:, None, :]
    close = (delta**2).sum(-1) < 0.18**2
    event = (
        (delta[1:, ..., 0] * delta[:-1, ..., 0] < 0)
        & (close[1:] | close[:-1])
        & pairs[1:]
        & pairs[:-1]
    )
    hit = np.vstack([np.zeros(n, bool), event.any(-1)])
    for k in range(1, T):
        hit[k] &= ~hit[max(0, k - 2) : k].any(0)
    return hit.cumsum(0), np.vstack(
        [np.zeros(n, int), ((~vis[:-1]) & vis[1:]).cumsum(0)]
    )


def movie(f, p, params, pool, n, seed, folder):
    y, ids = simulate(n, 128, seed)
    mask = hide(ids, seed + 10000)
    obs = np.where(mask[..., None], np.nan, y)
    rng = np.random.default_rng(seed + 59000)
    z = np.take_along_axis(phase_series(pool, 128, n, rng), ids, axis=1)
    shuffled = z.copy()
    for a, m in zip(shuffled, mask):
        a[~m] = rng.permutation(a[~m])
    cross, returns = crossings(y, ids, mask)
    rows = []
    for name, signal in [("Position", None), ("IQ", z), ("Shuffled", shuffled)]:
        kernel = f if signal is None else with_iq(f, table(obs, signal, params), folder)
        t, gap, draws = sample(
            kernel, obs, p, seed * 10, chains=6, burn=600, keep=200, thin=2
        )
        for j, k in enumerate(np.flatnonzero(gap)):
            r = t[k + 1]
            ix = np.flatnonzero(mask[r - 1, ids[r - 1].argsort()[ids[r]]])
            truth = ids[r, ix]
            if signal is None:
                rows.append(
                    dict(
                        frame=int(r),
                        truth=truth.tolist(),
                        crossings=cross[r, truth].tolist(),
                        returns=returns[r, truth].tolist(),
                    )
                )
            h = draws[:, :, k + 1].reshape(-1, n).argsort(1)
            P = marg(h, n)[ix]
            A, B = np.split(h, 2)
            rows[j][name] = dict(
                brier=((P - np.eye(n)[truth]) ** 2).sum(1).tolist(),
                top=(P.argmax(1) == truth).astype(int).tolist(),
                tv=float(abs(marg(A, n) - marg(B, n))[ix].sum(1).mean() / 2),
            )
    return rows


def summary(movies, n, tag, hard=False):
    a = [
        [r[tag]["brier"][i], r[tag]["top"][i]]
        for m in movies
        if m["n"] == n
        for r in m["rows"]
        for i in range(len(r["truth"]))
        if not hard or (r["crossings"][i] >= 2 and r["returns"][i] >= 2)
    ]
    return [len(a), *np.mean(a, axis=0).tolist()]


def run(folder):
    pools = {m: track(np.load(folder / f"iq{m}.npy")) for m in (10, 11, 12)}
    params = learn_phase(pools[10])
    p = fit()
    movies = []
    with tempfile.TemporaryDirectory() as d:
        f = compile_draw(d)
        for n in (8, 16):
            for j in range(10):
                src = 11 + j % 2
                seed = 80000 + n * 100 + j
                rows = movie(f, p, params, pools[src], n, seed, d)
                movies.append(dict(n=n, source=src, seed=seed, rows=rows))
                print(n, j, flush=True)
            for tag in ("Position", "IQ", "Shuffled"):
                print(
                    n,
                    tag,
                    [summary(movies, n, tag, h) for h in (False, True)],
                    flush=True,
                )
    data = dict(
        phase=params.tolist(),
        tracks={m: len(v) for m, v in pools.items()},
        movies=movies,
    )
    (OUT / "coherent_paths.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":"))
    )
    plot(movies)


def plot(movies):
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, (tag, label, c) in enumerate(
        zip(
            ["Position", "IQ", "Shuffled"],
            ["Position", "Position + IQ", "Shuffled IQ"],
            ["#7585a2", "#007968", "#b56c32"],
        )
    ):
        for i, n in enumerate((8, 16)):
            x = np.array(
                [
                    [np.mean(r[tag]["brier"]) for r in m["rows"]]
                    for m in movies
                    if m["n"] == n
                ]
            )
            ax[i].plot(np.arange(1, 22), x.mean(0), label=label, c=c, lw=2)
            ax[i].set(
                xlabel="Gap number",
                title=f"{n} bubbles",
                ylim=(0, 1.3),
                xticks=[1, 5, 10, 15, 21],
            )
        ax[2].bar(
            np.arange(2) + 0.26 * (j - 1),
            [summary(movies, n, tag, True)[2] for n in (8, 16)],
            0.25,
            color=c,
        )
    ax[0].set_ylabel("First-frame identity Brier")
    ax[2].set(
        xticks=[0, 1],
        xticklabels=[8, 16],
        xlabel="Bubbles",
        title="Repeated events, top-1",
        ylim=(0, 1),
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "coherent_paths.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
