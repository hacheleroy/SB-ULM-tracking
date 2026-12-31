"""Plot observed effects separately from label-informed opportunities."""

from .bridge_transfer import panels, output, grey, teal, blue, rust, navy, freq
from .retention_law import read
import numpy as np


def bars(ax, metric, d, models, dec=1):
    width = 0.8 / len(models)
    for j, (key, title, color) in enumerate(models):
        val = [u["metrics"][key][metric] for u in d]
        rect = ax.bar(
            np.arange(2) + (j - (len(models) - 1) / 2) * width,
            val,
            width * 0.94,
            label=title,
            color=color,
        )
        ax.bar_label(rect, fmt=f"%.{dec}f", fontsize=8, padding=3, color=navy)
    ax.set_xticks([0, 1], freq)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.13)


def figures():
    d = read("path_report")
    f, axs = panels(["Disjoint swaps", "Correct links gained", "Correct links lost"])
    for a, field in zip(axs, ["pairs", "gain", "lost"]):
        bars(
            a,
            field,
            d,
            [
                ("learned", "Learned policy", blue),
                ("oracle", "Greedy with true identities", grey),
            ],
            0,
        )
        a.set_yscale("symlog", linthresh=1)
        a.set_ylim(0, 1.8 * max(x["metrics"]["oracle"][field] for x in d))
        ticks = [0, 1, 10, 100, 1000] if field != "lost" else [0, 1, 10, 100]
        a.set_yticks(ticks, list(map(str, ticks)))
    output(f, axs[0], "crossing_pairs")
    f, axs = panels(
        ["Path Brier score", "Link F1 over 8 frames (%)", "Exact F1 at equal count (%)"]
    )
    models = [
        ("physical", "Physical tracker", grey),
        ("frames", "Frame loss", blue),
        ("whole", "Frame + path loss", teal),
    ]
    bars(axs[0], "path", d, models, 3)
    bars(axs[1], "f1", d, models)
    bars(
        axs[2],
        "exact_f1",
        d,
        [(k if k == "physical" else k + "_matched", v, c) for k, v, c in models],
    )
    output(f, axs[0], "path_decisions")
    f, axs = panels(
        [
            "Endpoint coverage (%)",
            "Link F1 over 8 frames (%)",
            "Exact F1 at equal count (%)",
        ]
    )
    models = [
        ("whole", "Original bank with swaps", grey),
        ("nearest", "Four nearest additions", blue),
        ("ranked", "Four learned additions", teal),
    ]
    bars(axs[0], "coverage", d, models)
    bars(axs[1], "f1", d, models)
    bars(axs[2], "exact_f1", d, [(k + "_matched", v, c) for k, v, c in models])
    for j, x in enumerate(d):
        axs[2].hlines(
            x["metrics"]["physical"]["exact_f1"],
            j - 0.42,
            j + 0.42,
            color=navy,
            linestyles="dashed",
        )
    output(f, axs[0], "corridor_test")


if __name__ == "__main__":
    figures()
