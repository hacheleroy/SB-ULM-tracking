"""Aggregate counts and paired contrasts without repeating timed runs."""

import json
import numpy as np
from .retention_law import OUT, read
from .gap_transfer import panels, output, grey, rust, teal, blue, navy


def f1(x):
    return 2 * x[..., 0] / (x[..., 1] + x[..., 2])


def interval(a, b, idx, metric=f1):
    point = metric(a.sum(0)) - metric(b.sum(0))
    draws = metric(a[idx].sum(1)) - metric(b[idx].sum(1))
    return dict(delta=point, ci=np.quantile(draws, [0.025, 0.975]).tolist())


def summarize(k):
    data = read(f"splice_from_{3-k}")
    rows = data["rows"]
    support = [x for x in read("hybrid_support") if x["k"] == k]
    audit = [x for x in read("splice_audit") if x["k"] == k]
    assert data["target"] == k and len(rows) == len(support) == len(audit) == 41
    for x, y, z in zip(rows, support, audit):
        assert x["start"] == y["start"] == z["start"]
        assert x["true"] == y["true"] == z["base"][2]
        assert x["physical"]["hard"]["correct"] == y["physical"] == z["base"][0]
    counts = {
        key: sum(x[key] for x in support)
        for key in support[0]
        if key not in ["k", "start"]
    }
    counts["ceiling"] = {
        m: 2 * counts[m] / (counts[m] + counts["true"])
        for m in ["old", "union", "expanded"]
    }
    # Circular blocks of five non-overlapping windows, conditional on movie.
    rng = np.random.default_rng(145)
    idx = ((rng.integers(41, size=(10000, 9, 1)) + np.arange(5)) % 41).reshape(
        10000, -1
    )[:, :41]
    z = {
        m: np.array([x[m] for x in audit])
        for m in ["base", "restricted", "all", "physical_mid", "sampled_mid"]
    }
    control = {k: dict(counts=v.sum(0).tolist(), f1=f1(v.sum(0))) for k, v in z.items()}
    control.update({m: sum(x[m] for x in audit) for m in ["added", "replaced"]})
    control["change"] = interval(z["all"], z["restricted"], idx)
    n = np.array([x["n"] for x in rows])
    res = {}
    for budget in ["2", "8", "-16"]:
        h = {}
        decisions = {}
        loss = {}
        for name in ["physical", "free", "empirical", "bridge", "tuned"]:
            r = [x[name] if name in x else x["runs"][budget][name] for x in rows]
            d = {
                m: np.average([x[m] for x in r], weights=n)
                for m in ["brier", "exist", "entropy"]
            }
            for m in ["steps", "ms", "different", "endpoint_different"]:
                if m in r[0]:
                    d[m] = np.mean([x[m] for x in r])
            loss[name] = np.column_stack([n * np.array([x["brier"] for x in r]), n])
            d["soft"] = (
                2
                * sum(x["tp"] for x in r)
                / (counts["true"] + sum(x["pred"] for x in r))
            )
            for tag in ["hard", "selected", "low"]:
                y = np.array(
                    [
                        [x[tag]["correct"], x[tag]["links"], a["true"]]
                        for x, a in zip(r, rows)
                    ]
                )
                tp, p, truth = y.sum(0)
                d[tag] = dict(
                    f1=f1(y.sum(0)),
                    precision=tp / p,
                    recall=tp / truth,
                    correct=float(tp),
                    links=float(p),
                    gain=float(sum(x[tag]["gain"] for x in r)),
                    lost=float(sum(x[tag]["lost"] for x in r)),
                )
                if tag == "selected":
                    decisions[name] = y
            h[name] = d
        h["contrasts"] = {
            m: dict(
                selected=interval(decisions["tuned"], decisions[m], idx),
                brier=interval(
                    loss["tuned"], loss[m], idx, lambda a: a[..., 0] / a[..., 1]
                ),
            )
            for m in ["physical", "free", "bridge", "empirical"]
        }
        res[budget] = h
    return dict(
        support=counts,
        cut=data["cut"],
        median_setup_ms=np.median([x["setup"] for x in rows]),
        audit=control,
        runs=res,
    )


def bars(ax, methods, func, groups=("2.84 MHz", "7.24 MHz")):
    w = 0.78 / len(methods)
    for j, (key, name, col) in enumerate(methods):
        ax.bar(
            np.arange(len(groups)) + (j - (len(methods) - 1) / 2) * w,
            func(key),
            w * 0.965,
            color=col,
            label=name,
        )
    ax.set(xticks=np.arange(len(groups)), xticklabels=groups)


def coverage(d):
    fig, (a, b, c) = panels(
        ["True links covered (%)", "Candidates per anchor", "Best possible F1 (%)"]
    )
    m = [
        ("old", "Arc bank", grey),
        ("union", "Add physical paths", blue),
        ("expanded", "Also extrapolate", teal),
    ]
    rows = [v["support"] for v in d]
    bars(a, m, lambda k: [100 * r[k] / r["true"] for r in rows])
    sizes = dict(old="old_size", union="union_size", expanded="candidates")
    bars(b, m, lambda k: [r[sizes[k]] / r["n"] for r in rows])
    bars(c, m, lambda k: [100 * r["ceiling"][k] for r in rows])
    for i, v in enumerate(d):
        c.hlines(
            v["audit"]["base"]["f1"] * 100,
            i - 0.42,
            i + 0.42,
            linestyles="--",
            color=navy,
        )
    for ax in (a, c):
        ax.set_ylim(0, 100)
    output(fig, a, "hybrid_support")


def audit(d):
    fig, (a, b, c) = panels(["Endpoint F1 (%)", "New correct links", "Interior F1 (%)"])
    rows = [x["audit"] for x in d]
    for ax, methods, fn in [
        (
            a,
            [
                ("base", "Physical", grey),
                ("restricted", "Reject only", blue),
                ("all", "Full bank", teal),
            ],
            lambda k: [100 * r[k]["f1"] for r in rows],
        ),
        (
            b,
            [("added", "After stop", teal), ("replaced", "Changed ID", rust)],
            lambda k: [r[k] for r in rows],
        ),
        (
            c,
            [
                ("physical_mid", "Physical", grey),
                ("sampled_mid", "Sampled paths", blue),
            ],
            lambda k: [100 * r[k]["f1"] for r in rows],
        ),
    ]:
        bars(ax, methods, fn)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=len(methods),
            frameon=False,
            fontsize=8,
            handlelength=1.15,
            columnspacing=0.9,
        )
    for ax in [a, c]:
        ax.set_ylim(0, 80)
    fig.savefig(OUT / "splice_audit.png", dpi=180, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def timing(d):
    fig, (a, b, c) = panels(
        ["Endpoint Brier at 8 ms", "Decoded F1 at 8 ms (%)", "Precision and recall (%)"]
    )
    r = [x["runs"]["8"] for x in d]
    m = [
        ("physical", "Physical", grey),
        ("empirical", "Empirical", rust),
        ("free", "Independent", navy),
        ("bridge", "Bridge", blue),
        ("tuned", "Brier-tuned", teal),
    ]
    bars(a, m, lambda k: [z[k]["brier"] for z in r])
    bars(b, m, lambda k: [z[k]["selected"]["f1"] * 100 for z in r])
    for j, (key, label, col) in enumerate([m[0], m[-1]]):
        bars_x = np.arange(4) + (j - 0.5) * 0.36
        c.bar(
            bars_x,
            [100 * z[key]["selected"][v] for z in r for v in ["precision", "recall"]],
            0.35,
            color=col,
        )
    c.set(
        xticks=range(4),
        xticklabels=["P", "R", "P", "R"],
        ylim=(0, 100),
        xlabel="2.84 MHz                7.24 MHz",
    )
    c.axvline(1.5, ls="--", color="#c5cddd", lw=1)
    output(fig, a, "splice_timing")


if __name__ == "__main__":
    d = [summarize(k) for k in [1, 2]]
    coverage(d)
    audit(d)
    timing(d)
    (OUT / "splice_summary.json").write_text(json.dumps(d, indent=2) + "\n")
