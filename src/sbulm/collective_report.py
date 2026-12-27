"""Paired, scene-level evaluation of collective proposals."""

from pathlib import Path
import json, sys
import numpy as np
import matplotlib.pyplot as plt
import torch
from .distill_eval import marginals, stats
from .association_bridge import OUT, interval


def evaluate(folder, mice):
    def load(tag):
        return [torch.load(folder / f"{tag}{m}.pt", weights_only=True) for m in mice]

    banks, runs = load("bank"), load("cycles")

    def cat(k):
        return torch.cat([b[k] for b in banks])

    ref = marginals(cat(8)[:, :, 24:])
    report = {}
    for j in (1, 2):
        for tag in ("Pairs", "Cycles", "FitPairs", "Fit"):
            k = tag + str(j)
            h = torch.cat([r[k]["h"] for r in runs])
            row, x = stats(marginals(h), ref, cat("truth"), cat("visible"))
            if tag == "Pairs":
                base = x
            if tag == "Cycles":
                fixed = x
            row["delta_vs_pairs_95_acc_brier_tv"] = interval(x, base)
            if tag == "FitPairs":
                matched = x
            if tag == "Fit":
                row["delta_vs_matched_95_acc_brier_tv"] = interval(x, matched)
                row["delta_vs_cycles_95_acc_brier_tv"] = interval(x, fixed)
            for field in ("seconds", "moves", "triples"):
                vals = [r[k][field] for r in runs]
                row[field] = float(np.mean(vals))
                if field == "seconds":
                    row["per_batch"] = vals
            report[k] = row
            print(
                k,
                *[
                    round(row[a], 4)
                    for a in (
                        "accuracy",
                        "brier",
                        "ece",
                        "endpoint_tv",
                        "seconds",
                        "moves",
                        "triples",
                    )
                ],
            )
    return report


def main(folder):
    report = dict(
        pair_weights=json.loads((folder / "pairs.json").read_text())[0],
        weights=json.loads((folder / "cycles.json").read_text()),
        nominal=evaluate(folder, [14, 15, 16]),
        stress=evaluate(folder, [17, 18, 19]),
    )
    (OUT / "cycles.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.65), layout="constrained")
    for a, key, title in zip(
        ax,
        ["brier", "ece", "seconds"],
        ["A   Final Brier score", "B   Calibration error", "C   Seconds per batch"],
    ):
        for j, (tag, name, c) in enumerate(
            zip(
                ["Pairs", "FitPairs", "Fit"],
                ["Pairs ×16", "Learned pairs", "Learned cycles"],
                ["#334971", "#d48136", "#007e73"],
            )
        ):
            vals = [
                report[t][tag + str(i)][key]
                for t in ["nominal", "stress"]
                for i in [1, 2]
            ]
            a.bar(np.arange(4) + 0.255 * (j - 1), vals, 0.24, label=name, color=c)
        a.set_xticks(range(4), ["1 pair", "2 pairs"] * 2)
        a.set_xlabel("SD 0.13                   SD 0.16")
        a.axvline(1.5, color=".6", ls=":")
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(top=ax[0].get_ylim()[1] * 1.25)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "cycles.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
