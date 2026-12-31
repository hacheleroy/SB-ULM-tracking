"""Rebuild the two scale studies without rerunning any timed computation."""

import json
import numpy as np
from .retention_law import OUT, read
from .gap_transfer import panels, output, teal, rust, grey, blue, navy

METHODS = ["uniform", "static", "adaptive", "learned", "gibbs"]


def contrast(d, ids):
    # Aggregate paired scene differences within a mouse before resampling.
    ids = np.where(np.asarray(ids) == 25, 15, ids)
    z = np.array([np.mean(np.array(d)[ids == i]) for i in range(13, 21)])
    rng = np.random.default_rng(136)
    ci = np.quantile(rng.choice(z, (10000, len(z))).mean(1), [0.025, 0.975])
    return dict(mean=z.mean(), ci=ci.tolist(), per_mouse=z.tolist())


def summary():
    r = [x for x in read("frontier_study") if x["split"] == "test"]
    for x, y in zip(r, read("refresh_paths"), strict=True):
        assert all(x[j] == y[j] for j in ["n", "k", "u"])
        assert x["exact"]["true"] == y["true"]
        x["refresh"] = y
    timed = read("timed_moves")["rows"]
    fixed = read("fixed_moves")["rows"]
    report = {}
    for n in [16, 32]:
        rows = [x for x in r if x["n"] == n]
        assert len(rows) == 36
        ids = [x["k"] for x in rows]
        d = dict(
            scenes=len(rows),
            peaks=np.mean([x["peaks"] for x in rows]),
            removed=np.mean([x["removed"] for x in rows]),
            greedy4000=sum(x["greedy"].get("peak", 30001) <= 4000 for x in rows),
            random4000=sum(not x["random"]["censored"] for x in rows),
            stress4000=sum(not x["stress"]["censored"] for x in rows),
            edges=np.median([x["edges"] for x in rows]),
            ms=np.median([x["cost"] for x in rows]),
            states=np.median([x["greedy"].get("peak", 30001) for x in rows]),
            conditional_states=np.median(
                [x["conditioned"]["max_states"] for x in rows]
            ),
        )
        for kind in ["free", "exact", "refresh"]:
            d[kind] = {
                k: np.mean([x[kind][k] for x in rows]) for k in ["brier", "f1", "pred"]
            }
            d[kind].update(
                {k: sum(x[kind][k] for x in rows) for k in ["true", "covered"]}
            )
        d["refresh_change"] = {
            key: contrast([x["refresh"][key] - x["exact"][key] for x in rows], ids)
            for key in ["brier", "f1"]
        }
        d["density"] = {}
        for width in [30, 21]:
            u = [x for x in rows if x["width"] == width]
            d["density"][width] = dict(
                ms=np.median([x["cost"] for x in u]),
                states=np.median([x["greedy"].get("peak", 30001) for x in u]),
            )
        for budget in [1, 4, "fixed"]:
            h = [
                x
                for x in (fixed if budget == "fixed" else timed)
                if x["n"] == n and (budget == "fixed" or x["ms"] == budget)
            ]
            assert len(h) == 36
            a = {k: np.array([x["methods"][k] for x in h]) for k in METHODS}
            t = {k: v.mean(0).tolist() for k, v in a.items()}
            for control in ["adaptive", "gibbs"]:
                t["versus_" + control] = contrast(
                    a["learned"][:, 1] - a[control][:, 1], [x["movie"] for x in h]
                )
            d[budget] = t
        report[n] = d
    (OUT / "frontier_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def scaling(d):
    fig, (a, b, c) = panels(
        ["Within 4,000 states (%)", "Peak states (median)", "Endpoint F1 (%)"]
    )
    x = np.arange(2)
    for j, (key, name, col) in enumerate(
        [
            ("random4000", "Random, 8 paths", grey),
            ("greedy4000", "Ordered, 8 paths", teal),
            ("stress4000", "Ordered, 12 paths", rust),
        ]
    ):
        a.bar(
            x + (j - 1) * 0.24,
            [100 * r[key] / 36 for r in d.values()],
            0.23,
            color=col,
            label=name,
        )
    for j, (w, name, col) in enumerate([(30, "Wider", blue), (21, "Denser", rust)]):
        b.bar(
            x + (j - 0.5) * 0.31,
            [r["density"][w]["states"] for r in d.values()],
            0.30,
            color=col,
            label=name,
        )
    for j, (key, name, col) in enumerate(
        [
            ("free", "Independent", grey),
            ("exact", "Exclusive", teal),
            ("refresh", "Regenerated", blue),
        ]
    ):
        c.bar(
            x + (j - 1) * 0.24,
            [r[key]["f1"] * 100 for r in d.values()],
            0.23,
            color=col,
            label=name,
        )
    for ax in (a, b, c):
        ax.set(xticks=x, xticklabels=["16", "32"], xlabel="Injected bubbles")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.29),
            ncol=2,
            frameon=False,
            fontsize=8,
            columnspacing=0.9,
            handlelength=1.4,
        )
    a.set_ylim(0, 105)
    b.set(yscale="log", ylim=(1, 4000))
    c.set_ylim(0, 25)
    fig.subplots_adjust(bottom=0.33)
    fig.savefig(OUT / "frontier_study.png", dpi=180, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def efficiency(d):
    fig, axes = panels(["At 1 ms", "At 4 ms", "At 512 updates"])
    for ax, key in zip(axes, [1, 4, "fixed"]):
        for j, (method, name, col) in enumerate(
            [
                ("static", "Static pairs", grey),
                ("adaptive", "Adaptive pairs", blue),
                ("learned", "Learned MH", teal),
                ("gibbs", "Gibbs", rust),
            ]
        ):
            ax.bar(
                np.arange(2) + (j - 1.5) * 0.185,
                [r[key][method][1] * 1e6 for r in d.values()],
                0.18,
                color=col,
                label=name,
            )
        ax.set(
            xticks=[0, 1],
            xticklabels=["16", "32"],
            xlabel="Injected bubbles",
            ylabel="Endpoint error × 10⁶",
        )
    output(fig, axes[0], "timed_moves")


if __name__ == "__main__":
    d = summary()
    scaling(d)
    efficiency(d)
