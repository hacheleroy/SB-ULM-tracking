"""Rebuild the plots and paired mouse summaries without any raw data."""

import json
import numpy as np
from .gap_transfer import average, panels, output, teal, rust, blue, grey, navy
from .retention_law import OUT, read, fit, moments


def retention():
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Match rate (%)",
            "7.24 MHz   /   Match rate (%)",
            "Block error at 32 (points)",
        ]
    )
    data = read("retention_law")
    transfer = {}
    for j, (ax, k) in enumerate(zip((a, b), ("1", "2"))):
        v = data[k]
        labels = list(map(str, v["lags"]))
        ax.plot(
            labels,
            100 * np.array(v["target"]),
            "o-",
            ms=6,
            color=navy,
            label="Observed",
        )
        transfer[k] = fit(moments(str(3 - int(k))))["latent"]
        for i, (key, label, col) in enumerate(
            [
                ("old", "Earlier bridge", grey),
                ("geometric", "Single decay", rust),
                ("independent", "Constant capture", blue),
                ("latent", "Latent model", teal),
            ]
        ):
            m = v["methods"][key]
            ax.plot(
                labels,
                100 * np.array(m["forecast"]),
                ls="--" if i < 3 else "-",
                marker="s" if i == 3 else ".",
                ms=4,
                color=col,
                label=label,
            )
            c.bar(j + 0.2 * (i - 1.5), 100 * m["mae"][2], width=0.18, color=col)
        ax.set(xlabel="Horizon (frames)", ylim=(0, 58))
    c.set(
        xticks=[0, 1],
        xticklabels=["2.84 MHz", "7.24 MHz"],
        xlabel="Mean absolute error",
    )
    output(fig, a, "retention_law")
    return transfer


def bridge():
    fig, (a, b, c) = panels(
        ["Identity Brier", "Endpoint F1 (%)", "Brier gain at 32 × 10³"]
    )
    d = read("latent_revisions")
    m = d["movies"]
    if len(m) != 9:
        raise ValueError("Incomplete recordings")
    cols = ["pred", "truth", "brier", "gap", "f1", "binary", "multi"]

    def series(key, col):
        return average(m, lambda z: [x[col] for x in z[key]])

    x = list(map(str, d["lags"]))
    summary = {}
    for key in d["models"]:
        summary[key] = {col: series(key, col).mean(0).tolist() for col in cols}
    for key, name, col in [
        ("single_fit", "One change", grey),
        ("proper", "Multiple, Brier only", rust),
        ("calibrated", "Multiple, Brier and rate", teal),
    ]:
        for ax, k, f in [(a, "brier", 1), (b, "f1", 100)]:
            ax.plot(
                x,
                f * np.array(summary[key][k]),
                color=col,
                label=name,
                marker="o",
                ms=4,
            )
            ax.set(xlabel="Horizon (frames)")
    idx = np.random.default_rng(124).integers(0, 8, (10000, 8))
    paired = {}
    for ref in ["single_fit", "proper", "same_weights"]:
        gain = (series(ref, "brier") - series("calibrated", "brier"))[:, -1]
        paired[ref] = dict(
            gains=gain.tolist(),
            interval=np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
        )
    y = np.array(paired["single_fit"]["gains"]) * 1000
    c.bar(np.arange(8), y, color=np.where(y > 0, teal, grey))
    c.axhline(0, color=navy, lw=0.8)
    c.set(xticks=np.arange(8), xticklabels=range(13, 21), xlabel="Mouse, vs one change")
    output(fig, a, "latent_revisions")
    return dict(
        means=summary,
        paired=paired,
        double_replacement={
            k: sum(v["calibrated"][-1][k] for v in m.values())
            for k in ["two_replaced", "two_correct"]
        },
    )


def matrix():
    fig, (a, b, c) = panels(
        [
            "Direction accuracy (%)",
            "Offset vs centre   /   AUC",
            "Elevation features   /   AUC",
        ]
    )
    d = read("matrix_offset")["clips"]
    x = list(d["18000"])

    def metric(part, key, which="complex", start="18000"):
        def value(r):
            return (
                np.mean(r["accuracy"])
                if key == "sign"
                else np.mean([s[key] for s in r["scores"][which]])
            )

        return [value(v[part]) for v in d[start].values()]

    for name, label, col in [
        ("azimuth", "Azimuth split", grey),
        ("interleaved", "Alternating rows", rust),
        ("elevation", "Elevation split", teal),
    ]:
        a.plot(
            x,
            100 * np.array(metric(name, "sign")),
            color=col,
            label=label,
            marker="o",
            ms=4,
        )
        b.plot(x, metric(name, "auc"), color=col, marker="o", ms=4)
    b.plot(x, metric("elevation", "auc", start="0"), color=navy, ls=":")
    a.plot([], [], color=navy, ls=":", label="Pre-bolus")
    for key, col, label in [
        ("angle", blue, "Phase only"),
        ("magnitude", navy, "Magnitude only"),
    ]:
        c.plot(x, metric("elevation", "auc", key), color=col, marker="s", ms=4, ls="--")
        a.plot([], [], color=col, ls="--", marker="s", ms=4, label=label)
    c.plot(x, metric("elevation", "auc"), color=teal, marker="o", ms=4)
    for ax in [a, b, c]:
        scale = 100 if ax == a else 1
        ax.set(ylim=(0.43 * scale, 1.04 * scale), xlabel="Imposed offset (mm)")
        ax.axhline(scale * 0.5, color=grey, lw=0.6)
    output(fig, a, "matrix_offset")


if __name__ == "__main__":
    result = dict(other_movie=retention(), bridge=bridge())
    matrix()
    (OUT / "retention_summary.json").write_text(json.dumps(result, indent=2) + "\n")
