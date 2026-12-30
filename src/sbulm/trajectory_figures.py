"""Figures and paired uncertainty estimates from the per-recording files."""

import json
import numpy as np
from .gap_transfer import panels, output, navy, teal, grey, rust, blue, OUT, average
from .cover_study import describe


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def generate():
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Recall (%)",
            "7.24 MHz   /   Recall (%)",
            "Equal budget   /   Recall (%)",
        ]
    )
    x = [1.25, 1.5, 2.0, 3.0, 4.0]
    for idx, (ax, z) in enumerate(zip((a, b), read("propose_links").values())):
        row = z["summary"]
        y = lambda k: 100 * row["coverage"][k][1] / row["truth"]
        for key, title, col in [
            ("nearest", "Nearest", grey),
            ("missing", "Trained on missing links", rust),
            ("normal", "All-link training", teal),
        ]:
            ax.plot(
                [1] + x,
                [y("union")] + [y(key + str(f)) for f in x],
                color=col,
                label=title,
                marker="o",
                ms=4,
            )
        ax.set(xticks=range(1, 5), xlabel="Budget relative to union")
        for j, (key, col) in enumerate([("union", navy), ("learned1", teal)]):
            h = y(key)
            pos = idx + (j - 0.5) * 0.34
            c.bar(
                pos,
                h,
                color=col,
                width=0.31,
                label=("Union" if not j else "Replacement") if idx == 0 else None,
            )
            c.text(pos, h + 1.5, f"{h:.1f}", ha="center", color=col, fontsize=9)
    c.set(
        xticks=[0, 1],
        xticklabels=["2.84 MHz", "7.24 MHz"],
        ylim=(0, 97),
        xlabel="Navy union   /   Green replacement",
    )
    output(fig, a, "propose_links")
    fig, (a, b, c) = panels(
        ["2.84 MHz   /   Brier", "7.24 MHz   /   Brier", "32-frame Brier reduction"]
    )
    for index, (ax, z) in enumerate(zip((a, b), read("track_persistence").values())):
        lag = [1, 4, 8, 16, 32, 64]
        for key, title, col in [
            ("fixed", "Fixed persistence", grey),
            ("size_only", "Length only", rust),
            ("same_length", "Within-length shuffle", blue),
            ("adapted", "Track features", teal),
        ]:
            ax.plot(
                range(6),
                [z["summary"][key][str(h)]["brier"] for h in lag],
                label=title,
                color=col,
                marker="o",
                ms=4,
                linestyle="--" if key == "same_length" else "-",
            )
        ax.set(xticks=range(6), xticklabels=lag, xlabel="Frame lag")

        def loss(row, key):
            v = np.array(row[key]["32"])
            return v[3].sum() / v[0].sum()

        for i, row in enumerate(z["blocks"]):
            delta = loss(row, "fixed") - loss(row, "adapted")
            c.scatter(index + (i - 1.5) * 0.09, delta * 1000, s=35, color=teal)
        m = 1000 * (
            z["summary"]["fixed"]["32"]["brier"]
            - z["summary"]["adapted"]["32"]["brier"]
        )
        c.text(index, m * 1.55, f"{m:.2f}", ha="center", fontsize=9, color=navy)
    c.set(
        yscale="log",
        ylim=(0.4, 200),
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["2.84 MHz", "7.24 MHz"],
        xlabel="Four blocks   /   1,000 × gain",
    )
    output(fig, a, "track_persistence")
    row = read("moving_echo")["movies"]
    elev = read("elevational_exit")["movies"]
    fig, (a, b, c) = panels(
        [
            "Four causes   /   Accuracy (%)",
            "Exit vs abrupt loss (%)",
            "Native detection Brier",
        ]
    )
    tests = {}
    for j, (key, label, col) in enumerate(
        [
            ("fixed", "Fixed site", grey),
            ("magnitude", "Motion, magnitude", blue),
            ("motion", "Motion, complex IQ", teal),
        ]
    ):
        for idx, name in enumerate(("matched", "stress")):
            v = average(row, lambda r: r[name][key]["accuracy"])
            a.bar(
                idx + (j - 1) * 0.235,
                100 * v.mean(),
                0.215,
                color=col,
                label=label if not idx else None,
            )
        b.plot(
            [0.5, 1, 1.5],
            [
                100 * average(elev, lambda r: r[w][key]["accuracy"]).mean()
                for w in ("0.5", "1.0", "1.5")
            ],
            color=col,
            marker="o",
            ms=4,
        )
        v = average(row, lambda r: r["native"]["brier"][key])
        c.bar(j, v.mean(), 0.72, color=col)
        c.text(
            j,
            v.mean() + 0.003,
            f"{v.mean():.5f}",
            color=navy,
            ha="center",
            fontsize=8.8,
        )
    a.axhline(25, ls=":", color=navy)
    a.set(
        xticks=[0, 1],
        xticklabels=["Nominal", "Stress"],
        ylim=(0, 65),
        xlabel="Balanced injections",
    )
    b.axhline(50, ls=":", color=navy)
    b.set(xticks=[0.5, 1, 1.5], ylim=(46, 91), xlabel="Relative beam width")
    c.set(
        xticks=range(3),
        xticklabels=["Fixed", "Magnitude", "Complex"],
        ylim=(0, 0.114),
        xlabel="Next central detection",
    )
    output(fig, a, "moving_echo")
    for name in ["matched", "stress", "native"]:
        for ctrl in ["fixed", "magnitude"]:
            v = average(
                row,
                lambda r: (
                    r[name]["motion"]["accuracy"] - r[name][ctrl]["accuracy"]
                    if name != "native"
                    else r[name]["brier"]["motion"] - r[name]["brier"][ctrl]
                ),
            )
            tests[name + "_" + ctrl] = describe(v)
    (OUT / "moving_contrasts.json").write_text(
        json.dumps(tests, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    generate()
