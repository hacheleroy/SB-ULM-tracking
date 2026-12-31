"""Regenerate the three figures from archived scores alone."""

import json
import numpy as np
from .retention_law import OUT, read
from .frontier_figures import contrast
from .gap_transfer import panels, output, teal, grey, rust, blue, navy


def injected():
    rows = read("rate_study")
    for name in ["crowd_study", "crowd_parts"]:
        for x, y in zip(rows, read(name), strict=True):
            assert all(x[k] == y[k] for k in ["n", "k", "u", "kind", "tile", "true"])
            x["scores"].update(y["scores"])
    result = {}
    for n in [32, 48]:
        for kind in ["line", "turn", "mixed"]:
            r = [x for x in rows if x["n"] == n and x["kind"] == kind]
            assert len(r) == 36
            d = {
                k: np.mean([x[k] for x in r])
                for k in ["true", "turn", "turn_brier", "mae"]
            }
            for name in r[0]["scores"]:
                d[name] = {
                    k: np.mean([x["scores"][name][k] for x in r])
                    for k in r[0]["scores"][name]
                }
            for a, b in [
                ("adaptive", "fixed"),
                ("adaptive", "line"),
                ("joint", "adaptive"),
                ("joint", "hit_only"),
                ("joint", "motion_only"),
                ("joint", "separate"),
                ("joint", "line"),
            ]:
                d[a + "-" + b] = {
                    m: contrast(
                        [x["scores"][a][m] - x["scores"][b][m] for x in r],
                        [x["k"] for x in r],
                    )
                    for m in ["f1", "brier"]
                }
            result[str(n) + "_" + kind] = d
    return result


def native():
    rows = read("rate_native")
    result = {"tiles": len(rows), "n": sum(x["n"] for x in rows)}
    group = lambda i: 15 if i == 25 else i
    for name in rows[0]["scores"]:
        d = {}
        for metric in ["near", "intensity"]:
            a = []
            for k in range(13, 21):
                data = [x for x in rows if group(x["k"]) == k]
                a.append(
                    sum(x["scores"][name][metric] for x in data)
                    / sum(x["n"] for x in data)
                )
            d[metric] = dict(mean=np.mean(a), per_mouse=a)
        result[name] = d
    for control in ["shuffled", "stationary", "adaptive", "line"]:
        result["joint-" + control] = contrast(
            np.array(result["joint"]["near"]["per_mouse"])
            - result[control]["near"]["per_mouse"],
            np.arange(13, 21),
        )
    return result


def ultra():
    out = {}
    for k in [1, 2]:
        r = [x for x in read("rate_ultra") if x["k"] == k]
        assert [x["start"] for x in r] == list(range(0, 489, 12))
        for x, y in zip(
            r, [z for z in read("rate_physical") if z["k"] == k], strict=True
        ):
            assert x["start"] == y["start"]
            x["scores"]["physical"] = y
        d = {a: sum(x[a] for x in r) for a in ["true", "n"]}
        for method in r[0]["scores"]:
            scores = [x["scores"][method] for x in r]
            stats = {a: sum(s[a] for s in scores) for a in ["links", "correct"]}
            stats["hard_f1"] = 2 * stats["correct"] / (d["true"] + stats["links"])
            if method == "physical":
                for field in ["covered", "physical_in"]:
                    stats[field] = sum(x[field] for x in scores)
            if method not in ("nearest", "physical"):
                stats["pred"] = sum(s["pred"] for s in scores)
                stats["f1"] = (
                    2 * sum(s["tp"] for s in scores) / (d["true"] + stats["pred"])
                )
                stats["brier"] = (
                    sum(s["brier"] * x["n"] for s, x in zip(scores, r)) / d["n"]
                )
            d[method] = stats
        out[k] = d
    return out


def bars(ax, methods, vals, labels):
    space = 0.8 / len(methods)
    for i, (key, name, color) in enumerate(methods):
        ax.bar(
            np.arange(len(labels)) + (i - (len(methods) - 1) / 2) * space,
            vals(key),
            space * 0.96,
            color=color,
            label=name,
        )
    ax.set(xticks=np.arange(len(labels)), xticklabels=labels)


def first(d):
    fig, (a, b, c) = panels(
        ["32 bubbles: F1 (%)", "48 bubbles: F1 (%)", "Turn probability (%)"]
    )
    for ax, n in [(a, 32), (b, 48)]:
        bars(
            ax,
            [
                ("line", "Straight", grey),
                ("fixed", "Fixed mixture", blue),
                ("adaptive", "Adaptive", teal),
            ],
            lambda m: [100 * d[f"{n}_{k}"][m]["f1"] for k in ("line", "turn", "mixed")],
            ["Line", "Turn", "Mixed"],
        )
        ax.set_ylim(0, 19)
    for n, color in [(32, blue), (48, rust)]:
        c.plot(
            range(3),
            [100 * d[f"{n}_{k}"]["turn"] for k in ("line", "turn", "mixed")],
            marker="o",
            label=str(n),
            color=color,
        )
    c.scatter(range(3), [0, 100, 50], c=grey, label="Design", marker="x")
    c.set(xticks=range(3), xticklabels=["Line", "Turn", "Mixed"], ylim=(-6, 106))
    c.legend(
        frameon=False,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 0.72),
        fontsize=8,
        columnspacing=0.6,
    )
    output(fig, a, "rate_prior")


def second(d):
    fig, axes = panels(["Endpoint F1 (%)", "Predicted links", "Brier score"])
    methods = [
        ("adaptive", "Before fitting", grey),
        ("separate", "Separate fit", blue),
        ("motion_only", "Motion only", navy),
        ("hit_only", "Detection only", rust),
        ("joint", "Joint fit", teal),
    ]
    for ax, key in zip(axes, ["f1", "pred", "brier"]):
        bars(
            ax,
            methods,
            lambda m: [
                d[f"{n}_mixed"][m][key] * (100 if key == "f1" else 1) for n in (32, 48)
            ],
            ["32 bubbles", "48 bubbles"],
        )
    for i, n in enumerate([32, 48]):
        axes[1].hlines(d[f"{n}_mixed"]["true"], i - 0.43, i + 0.43, ls="--", color=navy)
    output(fig, axes[0], "crowd_fit")


def third(u, d):
    fig, (a, b, c) = panels(
        ["ULTRA-SR: soft F1 (%)", "ULTRA-SR: hard F1 (%)", "Native peak proximity (%)"]
    )
    methods = [
        ("line", "Straight", grey),
        ("adaptive", "Adaptive", blue),
        ("joint", "Joint", teal),
    ]
    for ax, key in [(a, "f1"), (b, "hard_f1")]:
        bars(
            ax,
            methods
            + (
                [
                    ("nearest", "Distance", rust),
                    ("physical", "Physical stitching", navy),
                ]
                if ax == b
                else []
            ),
            lambda m: [100 * u[k][m][key] for k in (1, 2)],
            ["2.84 MHz", "7.24 MHz"],
        )
    for m, name, col in [
        ("joint", "Joint", teal),
        ("shuffled", "Shuffled", rust),
        ("stationary", "Still", grey),
    ]:
        c.plot(
            range(13, 21),
            100 * np.array(d[m]["near"]["per_mouse"]),
            marker="o",
            ms=4,
            lw=1.4,
            color=col,
            label=name,
        )
    c.set(xticks=range(13, 21), xlabel="Mouse")
    c.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        fontsize=8,
        columnspacing=0.65,
        handlelength=1,
    )
    c.set_ylim(10, 68)
    output(fig, b, "rate_transfer")


if __name__ == "__main__":
    data = dict(injections=injected(), ultra=ultra(), native=native())
    first(data["injections"])
    second(data["injections"])
    third(data["ultra"], data["native"])
    (OUT / "rate_summary.json").write_text(json.dumps(data, indent=2) + "\n")
