"""Freeze three exchange rules and score visible identities throughout a movie."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .marginal_time import OLD, REFIT, OUT
from .tempered_cut import batch, Bridge, tl, lc, scenes

TAGS = ["Original", "Mobility", "Marginal"]
BUDGET = 5.0
SEED = 138100


def counts(h):
    b, t, k, n = h.shape
    if not torch.equal(h.sort(-1).values, torch.arange(n).expand_as(h)):
        raise ValueError("non-permutation")
    v = torch.zeros(b, t, n, n, dtype=torch.float64)
    return (
        v.scatter_add_(
            -1, h.transpose(-1, -2), torch.ones_like(h.transpose(-1, -2), dtype=v.dtype)
        )
        / k
    )


def scores(p, truth, visible):
    y = torch.nn.functional.one_hot(truth, p.shape[-1])
    err = (p - y).square().sum(-1)
    hit = (p.argmax(-1) == truth).double()

    def mean(z, start, end):
        mask = visible[:, start:end]
        return ((z[:, start:end] * mask).sum((1, 2)) / mask.sum((1, 2))).tolist()

    out = {
        k: mean(err, s, e)
        for k, s, e in [
            ("path", 1, None),
            ("end", -1, None),
            ("early", 1, 32),
            ("middle", 32, 64),
            ("late", 64, 96),
            ("last", 96, None),
        ]
    }
    out["accuracy"] = mean(hit, 1, None)
    return out


def study(folder):
    assert torch.get_num_threads() == 1
    marginal = json.loads((OUT / "marginal_time.json").read_text())
    params = [OLD, REFIT, marginal["training"]["weights"]]
    result = dict(seed=SEED, weights=dict(zip(TAGS, params)), budget=BUDGET, rows=[])
    for mouse in range(14, 20):
        y, v, end, h, par = batch(
            folder, mouse, SEED, torch.tensor(OLD, dtype=torch.double)
        )
        pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
        yy, vv, truth = scenes(pool, SEED + mouse)
        assert (
            torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
        )
        row = dict(mouse=mouse, start=scores(counts(h), truth, v))
        # Interleave complete forward/backward passes across the three policies.
        state = [h] * 3
        clocks = np.zeros(3)
        snapshots = [[] for _ in TAGS]
        gens = [torch.Generator().manual_seed(SEED + 500 + mouse) for _ in TAGS]
        steps = [Bridge() for _ in TAGS]
        for j in range(40):
            for i in np.roll(np.arange(3), mouse + j):
                if clocks[i] > BUDGET and j >= 4:
                    continue
                w = torch.tensor(params[i], dtype=torch.double)
                start = time.process_time()
                state[i], _ = tl.sweep(
                    y, v, state[i], par, gens[i], bool(j % 2), w, step=steps[i]
                )
                clocks[i] += time.process_time() - start
                snapshots[i].append((float(clocks[i]), counts(state[i])))
            if j >= 3 and min(clocks) > BUDGET:
                break
        assert min(clocks) > BUDGET
        for tag, history in zip(TAGS, snapshots):
            m = sum(t <= BUDGET for t, _ in history)
            assert m >= 1
            r = dict(cpu=[t for t, _ in history], passes=m)
            for label, n in [("four", 4), ("timed", m)]:
                r[label] = scores(history[n - 1][1], truth, v)
                # Recycle the correlated draws of all completed passes, excluding initialization.
                r[label + "_mean"] = scores(
                    torch.stack([p for t, p in history[:n]]).mean(0), truth, v
                )
            row[tag] = r
        print(mouse, [row[k]["passes"] for k in TAGS], flush=True)
        result["rows"].append(row)
    summarize(result)
    (OUT / "path_marginals.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    plot(result)


def summarize(result):
    rows = result["rows"]
    result["start"] = {
        k: float(np.mean([r["start"][k] for r in rows])) for k in rows[0]["start"]
    }
    idx = np.random.default_rng(116).integers(6, size=(5000, 6))
    for label in ["four", "timed", "four_mean", "timed_mean"]:
        block = {}
        for tag in TAGS:
            a = {
                k: np.array([r[tag][label][k] for r in rows]).mean(1)
                for k in rows[0][tag][label]
            }
            block[tag] = {k: float(v.mean()) for k, v in a.items()}
            for metric in ["path", "end"]:
                d = a[metric] - np.array(
                    [r["Mobility"][label][metric] for r in rows]
                ).mean(1)
                block[tag][metric + "_minus_mobility_ci"] = np.quantile(
                    d[idx].mean(1), [0.025, 0.975]
                ).tolist()
                if label.endswith("_mean"):
                    diff = a[metric] - np.array(
                        [r[tag][label[:-5]][metric] for r in rows]
                    ).mean(1)
                    block[tag][metric + "_minus_final_pass_ci"] = np.quantile(
                        diff[idx].mean(1), [0.025, 0.975]
                    ).tolist()
        result[label] = block


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    for i, (tag, c) in enumerate(zip(TAGS, ["#355977", "#c67a38", "#008375"])):
        a = r["four"][tag]
        ax[0].plot(
            range(4),
            [a[k] for k in ["early", "middle", "late", "last"]],
            "-o",
            color=c,
            label=tag,
        )
        for j, k in enumerate(["path", "end"], 1):
            means = [r[s][tag][k] for s in ["four", "four_mean", "timed", "timed_mean"]]
            for start in (0, 2):
                ax[j].plot(
                    np.arange(start, start + 2) + 0.04 * (i - 1),
                    means[start : start + 2],
                    "o-",
                    color=c,
                )
            ax[j].set(
                xticks=range(4),
                xticklabels=["4", "4 avg", "5 s", "5 s avg"],
                xlabel="Sweeps or CPU time",
            )
    ax[0].set(
        xticks=range(4),
        xticklabels=["1–31", "32–63", "64–95", "96–127"],
        xlabel="Frames after initialization",
    )
    for a, title in zip(
        ax, ["A   Identity after 4 sweeps", "B   Visible detections", "C   Final frame"]
    ):
        a.set_ylabel("Brier score")
        a.spines[["right", "top"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "path_marginals.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
