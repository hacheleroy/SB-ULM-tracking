"""Plot the tracking, sampling and multi-view experiments from archived counts."""

import json
import numpy as np
from .gap_transfer import panels, output, navy, teal, grey, rust, blue, OUT


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def path():
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Identity F1 (%)",
            "7.24 MHz   /   Identity F1 (%)",
            "Link cost   /   F1 at 32 (%)",
        ]
    )
    h = ["1", "4", "8", "16", "32", "64"]
    for j, (ax, row) in enumerate(zip([a, b], read("path_objective").values())):
        m = row["metrics"]
        for method, label, col, marker in [
            ("old_only", "Joint on original links", grey, "s"),
            ("local", "Local objective", rust, "^"),
            ("joint", "Joint objective", teal, "o"),
        ]:
            ax.plot(
                h,
                [100 * m[method][v]["f1"] for v in h],
                label=label,
                color=col,
                marker=marker,
                ms=4,
            )
        ax.set(xlabel="Horizon (frames)")
        for i, k in enumerate(["local", "joint"]):
            x = np.array([j * 2.3, j * 2.3 + 1]) + (i - 0.5) * 0.38
            c.bar(
                x,
                [100 * m[k + s]["32"]["f1"] for s in ("", "_no_penalty")],
                width=0.35,
                color=[rust, teal][i],
            )
    c.set(
        xticks=[0, 1, 2.3, 3.3],
        xticklabels=["Tuned", "Zero", "Tuned", "Zero"],
        xlabel="2.84 MHz              7.24 MHz",
    )
    output(fig, a, "path_objective")


def exchange():
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Brier gain × 10³",
            "7.24 MHz   /   Brier gain × 10³",
            "32 frames   /   Brier gain × 10³",
        ]
    )
    for j, (ax, row) in enumerate(zip([a, b], read("exchange_bridge").values())):
        m = row["summary"]
        h = ["1", "8", "32", "64"]
        for i, (k, name, col) in enumerate(
            [
                (-row["exposure"], "Extensions only", blue),
                (row["exposure"], "Extensions and revisions", teal),
            ]
        ):
            gains = [
                1000
                * (m["0.0"]["scores"][v]["brier"] - m[str(k)]["scores"][v]["brier"])
                for v in h
            ]
            ax.bar(
                np.arange(4) + 0.36 * (i - 0.5),
                gains,
                width=0.34,
                label=name,
                color=col,
            )
        ax.axhline(0, c=navy, lw=0.7)
        ax.set(xticks=range(4), xticklabels=h, xlabel="Horizon (frames)")

        def score(part, k):
            n, s, *_ = part[str(k)]["scores"]["32"]
            return s / n

        gains = [
            1000 * np.mean([score(p, 0.0) - score(p, row["exposure"]) for p in block])
            for block in row["replicates"]
        ]
        c.bar(np.arange(4) + j * 5, gains, color=teal)
    c.set(
        xticks=[0, 1, 2, 3, 5, 6, 7, 8],
        xticklabels=list("1234") * 2,
        xlabel="2.84 MHz              7.24 MHz",
    )
    output(fig, a, "exchange_bridge")


def native():
    r = read("angle_return")
    rows = r["movies"]
    mice = list(range(13, 21))
    ix = np.random.default_rng(122).integers(0, 8, (10000, 8))
    results = dict(
        mice=mice,
        misses=sum(x["five"]["n"] for x in rows.values()),
        returns=sum(r["metadata"][k]["returns"] for k in rows),
    )
    for name in ["compound", "three", "five", "shuffle"]:
        values = [(int(k) if k != "25" else 15, v[name]) for k, v in rows.items()]
        s = np.array(
            [
                np.mean([v["brier_sum"] / v["n"] for k, v in values if i == k])
                for i in mice
            ]
        )
        if name == "compound":
            base = s.copy()
        results[name] = dict(
            per_mouse=s.tolist(),
            mouse_mean=s.mean(),
            event_mean=sum(v["brier_sum"] for k, v in values) / results["misses"],
            delta=(s - base).mean(),
            paired_interval=np.quantile(
                (s - base)[ix].mean(1), [0.025, 0.975]
            ).tolist(),
        )
    (OUT / "angle_contrasts.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def elevation():
    fig, (a, b, c) = panels(
        [
            "Native   /   Brier gain × 10³",
            "Simulation   /   AUC",
            "Steering   /   False alarms (%)",
        ]
    )
    r = native()
    a.bar(
        range(8),
        1000 * (np.array(r["compound"]["per_mouse"]) - r["five"]["per_mouse"]),
        color=navy,
        label="Five angles vs compound",
    )
    a.axhline(0, c=navy, lw=0.6)
    a.set(xticks=range(8), xticklabels=r["mice"], xlabel="Held-out mouse")
    d = read("elevation_design")["designs"]
    for k, name, col in [
        ("azimuth", "Common response", grey),
        ("offset", "Offset", blue),
        ("steer", "Steering", teal),
        ("hybrid", "Both", rust),
    ]:
        x = d[k]["nominal"]
        b.plot(
            list(x),
            [z["auc"] for z in x.values()],
            marker="o",
            ms=3,
            color=col,
            label=name,
        )
        a.plot([], [], marker="o", ms=3, color=col, label=name)
    b.set(xlabel="Reference SNR (dB)", ylim=(0.45, 1.02))
    q = d["steer"]
    for i, v in enumerate([q["nominal"]["10"], q["stress"], q["reference"]]):
        y = 100 * v["fpr"]
        c.bar(i, y, width=0.64, color=[teal, rust, blue][i])
        c.text(i, y + 0.45, f"{y:.1f}", ha="center", color=navy, fontsize=9)
    c.axhline(5, c=navy, lw=0.9, ls="--")
    c.set(
        xticks=range(3),
        xticklabels=["Ideal", "Drift", "Corrected"],
        ylim=(0, 19),
        xlabel="10 dB, nominal rate 5%",
    )
    output(fig, a, "elevation_design")


if __name__ == "__main__":
    path()
    exchange()
    elevation()
