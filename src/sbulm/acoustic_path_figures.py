"""Reproduce the three figures and paired contrasts from frozen results."""

import json
import numpy as np
from .gap_transfer import panels, output, average, navy, grey, teal, blue, rust
from .retention_law import read, OUT
from .matrix_events import describe


def crossings():
    cond = read("elevation_paths")["conditions"]
    measured = read("measured_crossings")
    fig, (a, b, c) = panels(
        ["Identity accuracy (%)", "Elevation error (mm)", "Joint coverage (%)"]
    )
    cases = [cond["matched"], cond["curved"], measured["methods"]]
    for j, (k, name, col) in enumerate(
        [
            ("strips_x", "Eight azimuth strips", grey),
            ("strips_y", "Eight elevation strips", rust),
            ("matrix", "2 × 4 subapertures", teal),
        ]
    ):
        x = np.arange(3) + (j - 1) * 0.25
        a.bar(
            x,
            [100 * z[k]["accuracy"] for z in cases],
            color=col,
            width=0.24,
            label=name,
        )
        b.bar(x, [z[k]["mae"] for z in cases], color=col, width=0.24)
    for ax in (a, b):
        ax.set(
            xticks=range(3),
            xticklabels=["On grid", "Curved", "Replay"],
            xlabel="Controlled crossing",
        )
    a.set_ylim(0, 102)
    a.axhline(50, c=navy, ls=":", lw=1)
    rows = [cond[k]["matrix"]["band"] for k in ("curved", "drift", "reference")] + [
        measured["band"]
    ]
    c.bar(range(4), [100 * r["simultaneous"] for r in rows], color=teal, width=0.68)
    c.axhline(90, c=navy, ls="--", lw=1)
    c.set(
        xticks=range(4),
        xticklabels=["Curved", "Drift", "Ref.", "Replay"],
        ylim=(0, 104),
        xlabel="Both paths, all 13 times",
    )
    output(fig, a, "elevation_paths")


def compare():
    old = read("latent_revisions")["movies"]
    new = read("path_decoder")["movies"]
    controls = read("path_controls")
    assert set(old) == set(new) == set(controls)
    cols = ["truth", "pred", "gap", "f1", "brier", "binary"]
    rows = {}
    for k, r in new.items():
        other = old[k]["calibrated"]
        for row in [*r.values(), *controls[k].values()]:
            np.testing.assert_equal(row["n"], [z["n"] for z in other])
            np.testing.assert_allclose(row["truth"], [z["truth"] for z in other])
        rows[k] = dict(
            r, **controls[k], previous={key: [z[key] for z in other] for key in cols}
        )
    means = {}
    for key in rows["13"]:
        means[key] = {
            col: average(rows, lambda r: r[key][col]).mean(0).tolist()
            for col in rows["13"][key]
            if col != "n"
        }
    rng = np.random.default_rng(128)
    ix = rng.integers(0, 8, (10000, 8))
    contrasts = {}
    for main, ref in [
        ("6", "previous"),
        ("6", "4"),
        ("6_-1", "previous"),
        ("6_-1", "4_-1"),
    ]:
        pair = {}
        for col in ["f1", "brier", "gap"]:
            z = average(rows, lambda r: r[main][col][-1] - r[ref][col][-1])
            pair[col] = dict(
                by_mouse=z.tolist(),
                delta=z.mean(),
                ci=np.quantile(z[ix].mean(1), [0.025, 0.975]).tolist(),
            )
        contrasts[main + " minus " + ref] = pair
    return dict(means=means, paired=contrasts)


def paths(stats):
    m = stats["means"]
    fig, (a, b, c) = panels(
        ["Endpoint F1 (%)", "Identity Brier", "32 frames   /   Return (%)"]
    )
    x = ["4", "8", "16", "32"]
    choices = [
        ("previous", "Revisions", grey),
        ("3", "Positions", blue),
        ("4", "With magnitude", rust),
        ("6", "With IQ", teal),
    ]
    for key, name, col in choices:
        a.plot(x, np.array(m[key]["f1"]) * 100, color=col, label=name, marker="o", ms=4)
        b.plot(x, m[key]["brier"], color=col, marker="o", ms=4)
    for ax in (a, b):
        ax.set(xlabel="Horizon (native frames)")
    c.bar(
        range(4),
        [100 * m[k]["pred"][-1] for k in ["previous", "6", "6_-1", "6_0"]],
        color=[grey, teal, teal, teal],
        width=0.66,
    )
    c.axhline(100 * m["6"]["truth"][-1], ls="--", c=navy)
    a.plot([], [], ls="--", c=navy, label="Observed rate")
    c.set(
        xticks=range(4),
        xticklabels=["Old", "−3", "−1", "0"],
        xlabel="Revisions and IQ logit offsets",
    )
    output(fig, a, "path_decoder")


def phantom():
    d = read("matrix_events")
    fig, (a, b, c) = panels(
        ["Dominant energy share", "Screen pass rate (%)", "RCA identity accuracy (%)"]
    )
    groups = list(d["events"].values())
    for i, g in enumerate(groups):
        a.scatter(
            [i] * len(g),
            [r["rank"] for r in g],
            s=8,
            c=grey if i < 2 else teal,
            alpha=0.6,
        )
    a.axhline(0.8, ls="--", c=navy)
    a.set(
        xticks=range(7),
        xticklabels=["0", "2", "4", "8", "12", "16", "18"],
        xlabel="Start frame (thousands)",
        ylim=(0, 1),
    )
    for j, (key, name, col) in enumerate(
        [
            ("single", "One source", teal),
            ("coherent_pair", "Close coherent pair", rust),
            ("pair", "Separated pair", blue),
        ]
    ):
        b.bar(
            np.arange(3) + 0.25 * (j - 1),
            [100 * v["accepted"] / v["n"] for v in d["controls"][key].values()],
            width=0.24,
            color=col,
            label=name,
        )
    b.set(
        xticks=range(3),
        xticklabels=["0", "6", "12"],
        xlabel="Injected channel SNR (dB)",
    )
    r = read("rca_pair")
    c.plot(
        list(map(float, r)),
        [v["known"]["accuracy"] * 100 for v in r.values()],
        color=navy,
        marker="o",
        ms=5,
    )
    c.set(
        xlabel="Simulated inter-shot correlation",
        ylim=(45, 90),
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    output(fig, b, "matrix_events")
    return dict(
        baseline=describe(sum(groups[:2], [])), contrast=describe(sum(groups[2:], []))
    )


if __name__ == "__main__":
    stats = compare()
    crossings()
    paths(stats)
    stats["native"] = phantom()
    (OUT / "acoustic_path_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
