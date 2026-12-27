"""Paired transition checks against the previous independent reference banks."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .distill_eval import stats, marginals
from .association_bridge import interval, OUT


def evaluate(folder, mice):
    def get(name):
        return [torch.load(folder / f"{name}{m}.pt", weights_only=True) for m in mice]

    b, k = get("bank"), get("kernel")
    cat = lambda key: torch.cat([a[key] for a in b])
    q = marginals(cat(8)[:, :, 24:])
    results = {}
    for tag in ["Barker", "Fast", "Learned"]:
        for j in [1, 2]:
            key = tag + str(j)
            pred = marginals(torch.cat([a[key]["paths"] for a in k]))
            scores, x = stats(pred, q, cat("truth"), cat("visible"))
            if key == "Barker1":
                base = x
            if key == "Fast1":
                fast = x
            scores["delta_vs_Barker1_95_acc_brier_tv"] = interval(x, base)
            if key == "Learned1":
                scores["delta_vs_Fast1_95_acc_brier_tv"] = interval(x, fast)
            scores["accepted_per_chain"] = float(np.mean([a[key]["moves"] for a in k]))
            results[key] = scores
            print(
                key,
                *[
                    round(scores[a], 4)
                    for a in [
                        "accuracy",
                        "brier",
                        "ece",
                        "endpoint_tv",
                        "accepted_per_chain",
                    ]
                ],
            )
    return results


def main(folder):
    report = {
        "weights": json.loads((folder / "kernel.json").read_text()),
        "nominal": evaluate(folder, [14, 15, 16]),
        "stress": evaluate(folder, [17, 18, 19]),
    }
    (OUT / "kernel.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for a, key, title in zip(
        ax,
        ["accepted_per_chain", "endpoint_tv", "brier"],
        [
            "A   Accepted swaps per chain",
            "B   Final total variation",
            "C   Final Brier score",
        ],
    ):
        for j, (tag, c) in enumerate(
            zip(["Barker", "Fast", "Learned"], ["#374d70", "#d98437", "#008578"])
        ):
            v = [
                report[t][tag + str(i)][key]
                for t in ["nominal", "stress"]
                for i in [1, 2]
            ]
            a.bar(
                np.arange(4) + 0.25 * (j - 1),
                v,
                0.24,
                color=c,
                label={"Fast": "Fixed ×16"}.get(tag, tag),
            )
        a.set_xticks(range(4), ["1 pair", "2 pairs"] * 2)
        a.set_xlabel("SD 0.13                   SD 0.16")
        a.axvline(1.5, color=".6", ls=":")
        a.set_title(title, fontsize=11)
        a.spines[["right", "top"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "kernel.png", dpi=180)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
