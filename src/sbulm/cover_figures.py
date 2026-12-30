"""Render the three benchmark panels from saved, aggregate outputs."""

import json
import numpy as np
from .gap_transfer import OUT, panels, output, average, navy, grey, teal, rust, blue


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def main():
    films = read("adaptive_policy")
    lags = [1, 4, 8, 16, 32, 64]
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Identity F1 (%)",
            "7.24 MHz   /   Identity F1 (%)",
            "32-frame F1 by block (%)",
        ]
    )
    for ax, row in zip((a, b), films.values()):
        for k, label, col in [
            ("physical", "Physical", grey),
            ("revision", "Revision", rust),
            ("adaptive", "Adaptive", teal),
            ("coverage", "Zero cutoff", blue),
        ]:
            y = [row["metrics"][k][str(h)]["f1"] * 100 for h in lags]
            ax.plot(
                range(6),
                y,
                "o",
                ms=4,
                color=col,
                label=label,
                ls="--" if k == "coverage" else "-",
            )
        ax.set(xticks=range(6), xticklabels=lags, xlabel="Frame lag", ylim=(0, 50))
    for l, r in enumerate(films.values()):
        for v in r["blocks"]:
            m = []
            for k in [("physical", "revision")[l], "adaptive"]:
                tp, p, n, _ = v["stats"][k]["32"]
                m.append(200 * tp / (p + n))
            c.plot([0, 1], m, "o-", ms=4, color=[blue, rust][l])
    c.set(
        xlim=(-0.25, 1.25),
        xticks=[0, 1],
        xticklabels=["Reference", "Adaptive"],
        xlabel="Blue 2.84 MHz   /   Red 7.24 MHz",
    )
    output(fig, a, "adaptive_policy")
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Pair Brier",
            "7.24 MHz   /   Pair Brier",
            "Two conditional paths",
        ]
    )
    for ax, r in zip((a, b), films.values()):
        for k, label, col in [
            ("", "Matching law", grey),
            ("demo", "Demo precision", blue),
            ("mix", "Persistent mixture", teal),
            ("point", "Certain link", rust),
        ]:
            ax.plot(
                range(6),
                [r["calibration"][k + str(h)]["brier"] for h in lags],
                "o-",
                ms=4,
                color=col,
                label=label,
            )
        ax.set(xticks=range(6), xticklabels=lags, xlabel="Frame lag", ylim=(0, 0.75))
    demo = read("bridge_example")
    for p, col in zip(demo["paths"], [teal, rust]):
        t = np.array(p["frames"])
        # Subtract the chord to show the deviation of the two paths.
        v = np.array(p["relative"])[:, 1]
        y = v - v[-1] * t / 8
        c.plot(t, y, "o-", color=col, ms=4)
        c.text(
            4,
            y[4] + (0.09 if col == teal else -0.17),
            str(p["count"]) + " / " + str(demo["accepted"]),
            ha="center",
            color=col,
            fontsize=9,
        )
    c.set(
        xticks=[0, 2, 4, 6, 8],
        xlabel="Frame offset   /   axial deviation in r",
        ylim=(-1.25, 0.4),
    )
    output(fig, a, "conditional_paths")
    rows = read("capture_model")["movies"]
    fig, (a, b, c) = panels(
        [
            "Survival per frame (%)",
            "Presence Brier at first miss",
            "Native detection Brier",
        ]
    )
    conditions = ["short", "long", "fading"]

    def val(m, k, v):
        return average(rows, lambda r: r[m][k][v])

    a.plot(range(3), [80, 96, 96], "o--", color=navy, label="Injected")
    for name, label, col in [
        ("binary", "Two states", grey),
        ("joint", "Three states", teal),
    ]:
        a.plot(
            range(3),
            [100 * val(m, name, "survival").mean() for m in conditions],
            "o-",
            color=col,
            label=label,
        )
    for j, (name, label, col) in enumerate(
        [
            ("binary", "Two states", grey),
            ("joint", "Three states", teal),
            ("adapt", "Local background", blue),
        ]
    ):
        b.bar(
            np.arange(3) + 0.24 * (j - 1),
            [val(m, name, "error").mean() for m in conditions],
            width=0.225,
            color=col,
        )
    for ax in [a, b]:
        ax.set(
            xticks=range(3),
            xticklabels=["Short", "Long", "Fading"],
            xlabel="Injected regime",
        )
    a.set(ylim=(77, 100))
    keys = ["binary", "joint", "adapt", "markov"]
    y = np.array([val("native", k, "brier") for k in keys])
    c.plot(range(4), y, color="#c0cee0", lw=1)
    c.plot(range(4), y.mean(1), color=navy, lw=1.5)
    for j, col in enumerate([grey, teal, blue, rust]):
        c.scatter(j, y[j].mean(), c=col, s=38, zorder=5)
    c.set(
        xticks=range(4),
        xticklabels=["Two", "Three", "Local", "Markov"],
        xlabel="Eight mice and their mean",
    )
    a.plot([], [], color=blue, lw=6, label="Local background")
    a.plot([], [], color=rust, lw=6, label="Markov")
    output(fig, a, "capture_model")


if __name__ == "__main__":
    main()
