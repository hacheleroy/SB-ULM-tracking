"""Rebuild paired summaries and figures from the archived path and phantom data."""

import json
import numpy as np
from .retention_law import read, OUT
from .gap_transfer import average, panels, output, navy, grey, teal, blue, rust


def summary():
    pair = read("paired_paths")["movies"]
    base = read("exclusive_lifetime")
    rows = {}
    for source, prefix in [
        (base, ""),
        (read("prefix_lifetime"), "time_"),
        (read("spatial_lifetime"), "space_"),
    ]:
        for m in source["13"]:
            for law in source["13"][m]:
                if law not in ("free", "exclusive"):
                    continue
                name = prefix + m + ("_free" if law == "free" else "")
                rows[name] = {
                    key: average(source, lambda r: r[m][law][key])
                    for key in source["13"][m][law]
                    if key != "n"
                }
    ix = np.random.default_rng(131).integers(8, size=(10000, 8))
    contrasts = {}
    for m, ref in [
        ("survival", "independent"),
        ("joint", "survival"),
        ("joint", "joint_free"),
        ("space_joint", "joint"),
        ("space_survival", "survival"),
        ("space_joint", "space_survival"),
    ]:
        delta = {}
        for key in ["brier", "f1", "binary"]:
            v = (rows[m][key] - rows[ref][key])[:, -1]
            delta[key] = dict(
                mouse=v.tolist(),
                mean=v.mean(),
                ci=np.quantile(v[ix].mean(1), [0.025, 0.975]).tolist(),
            )
        contrasts[m + "-" + ref] = delta
    mean = {m: {k: v.mean(0).tolist() for k, v in r.items()} for m, r in rows.items()}
    paired = average(pair, lambda r: r["mse"])
    report = dict(paired=paired.mean(0).tolist(), mean=mean, contrasts=contrasts)
    (OUT / "exclusive_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return paired, rows


def pairplot(paired):
    import matplotlib.ticker as mt

    fig, (a, b, c) = panels(
        ["Squared error at lag 32", "At 256 draws (× 1000)", "Error ratio by mouse"]
    )
    for j, (name, col) in enumerate(
        [("Repair", grey), ("Exclusive bridge", blue), ("Bridge + integration", teal)]
    ):
        a.plot(range(4), paired.mean(0)[:, j], "-o", color=col, label=name, lw=2, ms=5)
        v = paired[:, -1, j] * 1000
        b.bar(j, v.mean(), color=col, width=0.72)
        b.scatter(np.linspace(-0.22, 0.22, 8) + j, v, color=navy, s=12, alpha=0.8)
    a.set(
        yscale="log",
        xticks=range(4),
        xticklabels=[8, 32, 128, 256],
        xlabel="Path draws",
    )
    a.yaxis.set_major_formatter(mt.FormatStrFormatter("%.3g"))
    b.set(xticks=range(3), xticklabels=["Repair", "Bridge", "Integrated"])
    c.bar(range(8), paired[:, -1, 0] / paired[:, -1, 2], color=teal)
    c.set(xticks=range(8), xticklabels=range(13, 21), xlabel="Mouse ID")
    c.axhline(1, color=navy, ls=":")
    output(fig, a, "paired_paths")


def lifeplot(rows):
    fig, (a, b, c) = panels(
        ["Endpoint F1 (%)", "Identity Brier", "Spatial adjustment at lag 32"]
    )
    for m, name, col in [
        ("survival", "Lifetime", grey),
        ("joint", "Lifetime + IQ", rust),
        ("space_survival", "Lifetime, adjusted", blue),
        ("space_joint", "IQ, adjusted", teal),
    ]:
        for ax, key, scale in [(a, "f1", 100), (b, "brier", 1)]:
            ax.plot(
                range(4),
                rows[m][key].mean(0) * scale,
                "-o",
                color=col,
                label=name,
                ms=4,
            )
            ax.set(xticks=range(4), xticklabels=[4, 8, 16, 32], xlabel="Native frames")
    diff = (rows["space_joint"]["brier"] - rows["joint"]["brier"])[:, -1]
    c.bar(range(8), diff, color=[teal if x < 0 else rust for x in diff])
    c.axhline(0, color=navy, lw=0.8)
    c.set(
        xticks=range(8),
        xticklabels=range(13, 21),
        xlabel="Mouse ID",
        ylabel="Change in IQ Brier",
    )
    a.set_ylim(bottom=0)
    output(fig, a, "exclusive_lifetime")


def delayplot():
    d = read("rca_delays")
    fig, (a, b, c) = panels(
        ["Coherence magnitude", "Real component", "Phase correction by tube"]
    )
    x = np.arange(len(d["lag_ms"]))
    for name, k, col in [
        ("Contrast", "contrast", teal),
        ("Unpaired", "unpaired", grey),
        ("Pre-bolus", "baseline", blue),
    ]:
        a.plot(x, d[k], "-o", label=name, color=col, ms=4)
    for name, k, col in [("Raw", "real", rust), ("Corrected", "corrected", teal)]:
        b.plot(x, d[k], "-o", label=name, color=col, ms=4)
    for j, col in enumerate([teal, blue]):
        c.plot(x, d["corrected_by_tube"][j], "-o", label=f"Tube {j+1}", color=col, ms=4)
    for ax in [a, b, c]:
        ax.set(
            xticks=x,
            xticklabels=["0", ".25", ".5", "1", "2", "4", "8"],
            xlabel="Delay (ms)",
            ylim=(-0.13, 1.03),
        )
        ax.axhline(0, color=navy, lw=0.6)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(OUT / "rca_delays.png", facecolor="white", dpi=180)
    import matplotlib.pyplot as plt

    plt.close(fig)


if __name__ == "__main__":
    paired, rows = summary()
    pairplot(paired)
    lifeplot(rows)
    delayplot()
