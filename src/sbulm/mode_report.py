"""Endpoint calibration, diversity and paired scene comparisons."""

from pathlib import Path
import json, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from .association_bridge import interval, OUT
from .mode_start import MODES, K

TAGS = ["Warm", "Uniform", "Learned", "MAP"]


def summarize(h, y):
    # Every draw assigns exactly one identity to every endpoint.
    assert torch.equal(h.sort(-1).values, torch.arange(16).expand_as(h))
    p = torch.nn.functional.one_hot(h, 16).double().mean(1)
    conf, guess = p.max(-1)
    hit = (guess == y).double()
    score = (p - torch.nn.functional.one_hot(y, 16)).square().sum(-1)
    distinct = (p > 0).sum(-1).double()
    ece = sum(
        abs(((hit - conf) * ((10 * conf).long().clamp_max(9) == i)).mean())
        for i in range(10)
    )
    return dict(
        accuracy=float(hit.mean()),
        brier=float(score.mean()),
        confidence=float(conf.mean()),
        ece=float(ece),
        distinct=float(distinct.mean()),
        scene_brier=score.mean(1).tolist(),
    )


def main(folder):
    rows = [
        torch.load(folder / f"modes{i}.pt", weights_only=True) for i in range(14, 20)
    ]
    w = json.loads((folder / "mode_weights.json").read_text())
    out = dict(
        weights=w,
        components=MODES,
        chains=K,
        seconds={k: [[a for a, _ in row[k]] for row in rows] for k in TAGS},
    )
    for label in ("start", "four", "six_seconds"):
        block = {}
        for tag in TAGS:
            counts = [
                {
                    "start": 2,
                    "four": 4,
                    "six_seconds": sum(a <= 6 for a, _ in row[tag]),
                }[label]
                for row in rows
            ]
            assert min(counts) >= 2
            h = torch.cat([r[tag][c - 1][1] for r, c in zip(rows, counts)])
            block[tag] = dict(
                **summarize(h, torch.cat([r["truth"] for r in rows])), sweeps=counts
            )
        a = np.array(block["Learned"]["scene_brier"])
        for tag in TAGS:
            row = block[tag]
            row["learned_minus_method_95"] = interval(a, np.array(row["scene_brier"]))
            print(label, tag, {k: v for k, v in row.items() if k != "scene_brier"})
        out[label] = block
        if label != "start":
            block["Learned"]["change_from_start_95"] = interval(
                a, np.array(out["start"]["Learned"]["scene_brier"])
            )
    (OUT / "mode_start.json").write_text(
        json.dumps(out, allow_nan=False, indent=2) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.8), layout="constrained")
    colors = ["#324f70", "#aa6733", "#008675", "#87446b"]
    names = ["MAP + pairs", "Uniform + pairs", "Learned + pairs", "MAP only"]
    for panel, metric, title in zip(
        ax,
        ["brier", "accuracy", "distinct"],
        [
            "A   Identity Brier score",
            "B   Final accuracy (%)",
            "C   Identities per detection",
        ],
    ):
        for j, k in enumerate(TAGS):
            y = [
                out[b][k][metric] * (100 if metric == "accuracy" else 1)
                for b in ["start", "four", "six_seconds"]
            ]
            panel.plot(
                np.arange(3) + 0.025 * (j - 1.5),
                y,
                "o-",
                color=colors[j],
                label=names[j],
                lw=1.6,
                ms=5,
            )
        panel.set_xticks(range(3), ["2 passes", "4 passes", "6 CPU s"])
        panel.set_title(title, fontsize=11)
        panel.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "mode_start.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
