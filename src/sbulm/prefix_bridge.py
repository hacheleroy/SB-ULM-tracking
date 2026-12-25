"""Finite discrete bridge on labelled prefixes with a posterior terminal law."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax, logsumexp
import matplotlib.pyplot as plt
from .three_bubbles import run
from .simulation import MultiSlotCrossingConfig, simulate_multislot_crossing
from .identity import windows

OUT = Path("results/bridge")


def transitions(edges, horizon):
    """Truncate the backward partition sum after horizon future observations."""
    kernels = []
    for j in range(len(edges)):
        s = edges[min(j + horizon, len(edges) - 1)]
        for t in range(min(j + horizon, len(edges) - 1) - 1, j - 1, -1):
            s = edges[t] + logsumexp(s, axis=-1).reshape(edges[t].shape)
        kernels.append(softmax(s, axis=-1))
    return kernels


def law(kernels):
    q = np.ones((len(kernels[0]), 1))
    for k in kernels:
        q = (q[:, :, None] * k).reshape(len(q), -1)
    return q


def draw(kernels, seed, samples=512):
    g = np.random.default_rng(seed)
    n = len(kernels[0])
    i = np.zeros((n, samples), int)
    for k in kernels:
        z = k[np.arange(n)[:, None], i]
        i = 6 * i + (g.random((n, samples, 1)) > z.cumsum(-1)[..., :-1]).sum(-1)
    return i


def empirical(i, p, q, correct):
    out = []
    for ids, a, b in zip(i, p, q):
        w = a[ids] / b[ids] if correct else np.ones(len(ids))
        hist = np.bincount(ids, w / w.sum(), minlength=len(a))
        out.append(
            [0.5 * abs(hist - a).sum(), a[hist == 0].sum(), w.sum() ** 2 / (w @ w)]
        )
    return np.mean(out, 0).tolist()


def trial(seed, sigma, sep, count=128):
    cfg = MultiSlotCrossingConfig(central_separation=sep, localization_std=sigma)
    a = np.stack(
        [
            simulate_multislot_crossing(cfg, seed=i)[1].detections
            for i in range(seed, seed + count)
        ]
    )
    logp, x = run(a, sigma)
    p = np.exp(logp)
    edges = [e[..., 0] for e in x]
    result = {}
    for h in range(4):
        k = transitions(edges, h)
        q = law(k)
        if h == 3:
            np.testing.assert_allclose(q, p, atol=1.0e-12)
        i = draw(k, seed + 50000)
        tv = 0.5 * abs(p - q).sum(1)
        result[h] = dict(
            law_tv=float(tv.mean()),
            per_scene_tv=tv.tolist(),
            raw=empirical(i, p, q, False),
            corrected=empirical(i, p, q, True),
        )
    return result


def real(folder):
    result = {}
    for mouse in range(7, 11):
        y = windows(folder, mouse)
        left = y[:, 0, 3] - y[:, 1, 3]
        close = np.linalg.norm(left, axis=1) < 75
        result[mouse] = {}
        for gap in (3, 5, 6):
            right = y[:, 0, 4 + gap] - y[:, 1, 4 + gap]
            # Exchange-invariant difference between the two matching costs.
            margin = (left * right).sum(1)
            result[mouse][gap] = dict(
                n=len(y),
                wrong=int((margin < 0).sum()),
                ties=int((margin == 0).sum()),
                close_n=int(close.sum()),
                close_wrong=int(((margin < 0) & close).sum()),
            )
    return result


def main(folder):
    synth = {
        k: trial(620000 + 500 * j, s, d)
        for j, (k, s, d) in enumerate(
            [("offset", 0.12, 0.12), ("simultaneous", 0.12, 0.0), ("noisy", 0.24, 0.0)]
        )
    }
    live = real(folder)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "bridge.json").write_text(
        json.dumps(
            dict(synthetic=synth, ulmshare=live, columns=["tv", "missing_mass", "ess"]),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    plot(synth, live)


def plot(synth, live):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for col, (name, r) in zip(["#24697d", "#c46b32", "#684993"], synth.items()):
        print(
            name,
            [[row["law_tv"], row["raw"][0], row["corrected"][0]] for row in r.values()],
        )
        ax[0].plot(
            range(4), [row["law_tv"] for row in r.values()], "o-", label=name, color=col
        )
        ax[1].plot(range(4), [row["raw"][0] for row in r.values()], "o-", color=col)
        ax[1].plot(
            range(4), [row["corrected"][0] for row in r.values()], "x--", color=col
        )
    for a, title in zip(ax[:2], ["A   Exact proposal law", "B   512 draws per scene"]):
        a.set(
            title=title,
            xticks=range(4),
            xlabel="Future frames included",
            ylabel="Mean total variation",
            ylim=(0, None),
        )
    ax[0].legend(fontsize=8)
    ax[1].text(
        0.97,
        0.93,
        "Solid   raw\nDashed   reweighted",
        transform=ax[1].transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    for gap in (3, 5, 6):
        counts = {
            k: sum(m[gap][k] for m in live.values())
            for k in ["n", "wrong", "close_n", "close_wrong", "ties"]
        }
        print(gap, counts)
        for j, key in enumerate(["", "close_"]):
            den = counts[key + "n"]
            num = counts[key + "wrong"]
            if den:
                pos = [3, 5, 6].index(gap) + (j - 0.5) * 0.42
                ax[2].bar(
                    pos,
                    100 * num / den,
                    width=0.39,
                    color=["#24697d", "#c46b32"][j],
                    label=["All", "Below 75 µm"][j] if gap == 3 else None,
                )
                ax[2].text(
                    pos, 100 * num / den + 0.25, f"{num}/{den}", ha="center", fontsize=7
                )
    ax[2].set(
        title="C   ULMShare endpoints",
        xlabel="Hidden frames",
        ylabel="Disagreement (%)",
        xticks=[0, 1, 2],
        xticklabels=[3, 5, 6],
    )
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.45 + 1)
    ax[2].legend(fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "bridge.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
