"""Matched full-permutation, pairwise and optimization runs."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .mode_report import interval, summarize, OUT


def report(folder):
    rows = torch.load(folder / "whole.pt", weights_only=True)
    post = torch.load(folder / "post.pt", weights_only=True)
    assert len(rows) == len(post) == 6
    for r, t in zip(rows, post):
        for key in ["truth", "start"]:
            assert torch.equal(r[key], t[key])
        r.update(t)
    truth = torch.cat([r["truth"] for r in rows])
    base = summarize(torch.cat([r["start"] for r in rows]), truth)
    results = dict(
        start=base,
        weights={
            k: json.loads((folder / (k + "_weights.json")).read_text())
            for k in ["whole", "post"]
        },
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.3, 3.6), layout="constrained")
    names = ["Pairs", "Balanced", "Learned", "Post", "MAP"]
    colors = ["#32547a", "#cb7a2a", "#93527a", "#008577", "#535963"]
    for k, c in zip(names, colors):
        trials = [
            summarize(torch.cat([r[k][i][1] for r in rows]), truth) for i in range(4)
        ]
        clock = np.array([[x[0] for x in r[k]] for r in rows])
        changes = np.array([[x[2] for x in r[k]] for r in rows])
        result = dict(
            sweeps=trials,
            seconds=clock.tolist(),
            avg_seconds=clock[:, -1].mean(),
            change_fraction=changes.sum() / (72 * 12 * 127 * 4),
        )
        results[k] = result
        if k not in ["Pairs", "MAP"]:
            sizes = np.sum([r[k + "_sizes"] for r in rows], axis=0)
            assert sizes.sum() == 72 * 12 * 127 * 4 and sizes[1:].sum() == changes.sum()
            result.update(
                sizes=sizes.tolist(), large_fraction=sizes[4:].sum() / sizes.sum()
            )
            ax[1].bar(
                np.arange(3) + 0.25 * (names.index(k) - 2),
                np.array([sizes[2], sizes[3], sizes[4:].sum()]) * 100 / sizes.sum(),
                0.24,
                label=k,
                color=c,
            )
        y = [a["brier"] for a in [base] + trials]
        ax[0].plot(range(5), y, ".-", color=c, label=k)
        ax[2].scatter(clock[:, -1].mean(), y[-1], color=c, label=k, s=58)
        for other in ["Pairs", "Balanced", "Learned"]:
            if other in results and k != other:
                result[k + "_minus_" + other + "_95"] = interval(
                    np.array(trials[-1]["scene_brier"]),
                    np.array(results[other]["sweeps"][-1]["scene_brier"]),
                )
        print(
            k,
            [round(trials[-1][v], 5) for v in ["brier", "accuracy", "ece"]],
            {k: v for k, v in result.items() if k not in ["seconds", "sweeps"]},
        )
    print("start", base["brier"])
    ax[0].set(xlabel="Passes after initialization", xticks=range(5))
    ax[0].legend(fontsize=8, frameon=False, ncol=2)
    ax[1].set(
        xticks=range(3),
        xticklabels=["2", "3", "4+"],
        xlabel="Reassigned tracks",
        yscale="log",
    )
    ax[1].legend(fontsize=8, frameon=False)
    ax[2].set(xlabel="CPU seconds per batch", ylabel="Brier score")
    for a, title in zip(
        ax,
        [
            "A   Endpoint Brier score",
            "B   Accepted changes (% of cuts)",
            "C   Four-pass cost",
        ],
    ):
        a.set_title(title, loc="left", fontsize=11, weight="bold")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.18)
    fig.savefig(OUT / "global_cut.png", dpi=170)
    (OUT / "global_cut.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
