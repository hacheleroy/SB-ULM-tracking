"""Reproduce the three transfer studies with earlier benchmark files unchanged."""

import json, sys
from pathlib import Path
import numpy as np
from . import entropy_bridge as eb, long_returns as lr, masked_iq as iq
from .continuous_bridge import OUT, TEST, rb


def panels(titles):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.75))
    fig.subplots_adjust(left=0.062, right=0.981, top=0.855, bottom=0.263, wspace=0.31)
    for index, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(
            "ABC"[index] + "   " + title,
            loc="left",
            fontsize=11.8,
            fontweight="bold",
            pad=11,
            color=navy,
        )
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#abb9c8")
        ax.grid(axis="y", color="#e2e7ee")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9.2, pad=4, colors=navy)
    return fig, axes


navy, grey, teal, rust, blue = "#203651", "#66788c", "#007e70", "#bf4f2c", "#375797"
freq = ["2.84 MHz", "7.24 MHz"]


def output(fig, ax, name):
    import matplotlib.pyplot as plt

    h, l = ax.get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="lower center",
        frameon=False,
        ncol=len(l),
        fontsize=9.5,
        columnspacing=1.5,
    )
    fig.savefig(OUT / (name + ".png"), facecolor="white", dpi=180)
    plt.close(fig)


def uncertainty(d):
    fig, (a, b, c) = panels(
        [
            "Coverage at 2.84 MHz (%)",
            "Coverage at 7.24 MHz (%)",
            "Joint path log loss (nats)",
        ]
    )
    q = np.arange(10, 100, 10)
    for ax in [a, b]:
        ax.plot([0, 100], [0, 100], ls=":", color=grey)
        ax.set(xlim=(0, 100), ylim=(0, 100))
        ax.set_xlabel("Nominal coverage (%)", fontsize=9.5)
    for i, (key, label, col) in enumerate(
        [
            ("brownian", "Brownian", grey),
            ("learned_free", "Unregularized mixture", rust),
            ("learned_one", "Regularized Gaussian", blue),
            ("learned", "Regularized mixture", teal),
        ]
    ):
        for ax, k in zip([a, b], ["1", "2"]):
            ax.plot(
                q,
                100 * np.array(d[k]["results"][key]["coverage"]),
                color=col,
                lw=2,
                marker="o",
                ms=3,
                label=label,
            )
        y = [d[k]["results"][key]["nll"] for k in ["1", "2"]]
        x = np.arange(2) + 0.215 * (i - 1.5)
        c.bar(x, y, color=col, width=0.18)
        for j, v in zip(x, y):
            c.text(j, v + 0.52, f"{v:.1f}", ha="center", color=navy, fontsize=8.5)
    c.set(ylim=(0, 24), xticks=[0, 1], xticklabels=freq)
    output(fig, a, "entropy_bridge")


def tracking(d):
    fig, (a, b, c) = panels(
        [
            "Identity F1 · 2.84 MHz (%)",
            "Identity F1 · 7.24 MHz (%)",
            "Missed-state Brier score",
        ]
    )
    for ax, k in zip((a, b), ("1", "2")):
        for key, label, color, style in [
            ("history", "Velocity filter", grey, "--"),
            ("stitched", "Filter + learned links", teal, "-"),
            ("links", "Neural links", blue, ":"),
            ("joint", "Joint model", rust, "-"),
        ]:
            y = [
                d[k]["summary"][key]["identity"][str(h)]["all_f1"] * 100
                for h in lr.LAGS
            ]
            ax.plot(
                range(6),
                y,
                ls=style,
                lw=2.2,
                marker="o" if key != "links" else "s",
                ms=3.6,
                color=color,
                label=label,
            )
        ax.set(xticks=range(6), xticklabels=lr.LAGS, ylim=(0, 51))
        ax.set_xlabel("Frame separation", fontsize=9.5)
    for i, (key, text) in enumerate(
        [("joint", "Raw"), ("calibrated", "Adjusted"), ("history", "Prior")]
    ):
        v = [d[k]["summary"][key]["brier"] for k in ("1", "2")]
        for j, z in enumerate(v):
            c.bar(
                i + 0.33 * (j - 0.5), z, width=0.31, color=navy if j == 0 else "#9aafc4"
            )
            c.text(
                i + 0.33 * (j - 0.5),
                z + 0.01,
                f"{z:.3f}",
                ha="center",
                color=navy,
                fontsize=8.4,
            )
    c.set(xticks=range(3), xticklabels=["Raw", "Adjusted", "Prior"], ylim=(0, 0.365))
    c.text(
        0.97,
        0.96,
        "Dark bars     2.84 MHz\nLight bars     7.24 MHz",
        transform=c.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=navy,
    )
    output(fig, a, "long_returns")


def acoustic(d):
    fig, (a, b, c) = panels(
        ["All pixels · NMSE", "Peak regions · NMSE", "Change from background"]
    )
    methods = [
        ("linear_time", "Interpolation"),
        ("background", "Background"),
        ("bridge", "Frozen bridge"),
        ("gated", "Neural"),
        ("innovations", "Linear residual"),
        ("with_bridge", "Residual + bridge"),
    ]
    for ax, key in [(a, "nmse"), (b, "peaks")]:
        for i, (method, label) in enumerate(methods):
            v = d["mean"][method][key]
            col = (
                teal
                if method == "with_bridge"
                else navy if method == "background" else "#8195ab"
            )
            ax.barh(i, v, color=col, height=0.66)
            ax.text(
                v + 0.012 * d["mean"]["linear_time"][key],
                i,
                f"{v:.4f}",
                va="center",
                fontsize=8.5,
                color=navy,
            )
        ax.set_xlim(0, 0.121 if ax == a else 0.033)
        ax.set_yticks(range(6), [x[1] for x in methods] if ax == a else [])
        ax.invert_yaxis()
        ax.grid(False)
    fig.subplots_adjust(left=0.117, wspace=0.21)
    x = np.arange(len(d["rows"]))
    for key, col, name, marker in [
        ("nmse", teal, "All pixels", "o"),
        ("peaks", rust, "Peak regions", "^"),
    ]:
        delta = [
            1000 * (v["scores"]["with_bridge"][key] - v["scores"]["background"][key])
            for v in d["rows"].values()
        ]
        c.scatter(x, delta, c=col, s=32, marker=marker, label=name)
    c.axhline(0, color=grey, ls="--", lw=0.9)
    c.set_xticks(x, ["13", "14", "15a", "15b", "16", "17", "18", "19", "20"])
    c.set_xlabel("Movie   ·   ΔNMSE × 1,000", fontsize=9.2)
    output(fig, c, "masked_iq")


def save(data):
    (OUT / "bridge_transfer.json").write_text(
        json.dumps(data, indent=2, allow_nan=False, default=float) + "\n"
    )
    uncertainty(data["entropy"])
    tracking(data["long"])
    acoustic(data["iq"])


def main(root, mouse):
    entropy = {str(k): eb.run(root, k) for k in (1, 2)}
    long = {str(k): lr.run(root, k) for k in (1, 2)}
    rb.acquire(mouse)
    fields = iq.summarize({str(k): iq.run(mouse, k) for k in TEST})
    save(dict(entropy=entropy, long=long, iq=fields))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
