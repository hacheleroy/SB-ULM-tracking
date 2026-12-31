"""Summarise paired measurements. No training or timed runs required."""

import json
import numpy as np
from .frontier_figures import contrast
from .retention_law import read, OUT
from .gap_transfer import panels, output, teal, rust, grey, blue, navy


def compare(rows, key, a, b):
    return contrast(
        [x["scores"][a][key] - x["scores"][b][key] for x in rows],
        [x["k"] for x in rows],
    )


def paired():
    data = read("local_pairs")["rows"]
    result = {}
    for n in (16, 32):
        for ms in (1, 4, None):
            rows = [x for x in data if x["n"] == n and x["ms"] == ms]
            assert len(rows) == 36
            a = {
                k: np.array([x["methods"][k] for x in rows]) for k in rows[0]["methods"]
            }
            rec = {k: v.mean(0).tolist() for k, v in a.items()}
            rec["changes"] = {
                k: contrast(a["learned"][:, 1] - v[:, 1], [x["k"] for x in rows])
                for k, v in a.items()
                if k != "learned"
            }
            result[f'{n}_{ms or "fixed"}'] = rec
    return result


def aggregate(data):
    result = {}
    for n, turn in sorted({(x["n"], x["turn"]) for x in data}):
        rows = [x for x in data if x["n"] == n and x["turn"] == turn]
        assert len(rows) == 36
        rec = {k: sum(x[k] for x in rows) for k in ["matched", "missing"]}
        for name in rows[0]["scores"]:
            a = [x["scores"][name] for x in rows]
            rec[name] = {
                k: float(np.mean([x[k] for x in a])) for k in ["f1", "brier", "pred"]
            }
            rec[name].update(
                recall_missing=sum(x["recovered"] for x in a) / rec["missing"],
                wins=sum(x["wins"] for x in a),
                top=sum(x["matched_top"] for x in a),
                mean_chain_difference=(
                    np.mean([x["gap"] for x in a]) if a[0]["gap"] is not None else None
                ),
            )
        rec["changes"] = {}
        for a, b in [
            ("boost", "old"),
            ("boost", "independent"),
            ("boost", "plain"),
            ("plain", "coarse"),
            ("arcs", "dense"),
            ("arcs", "boost"),
        ]:
            if a in rec and b in rec:
                rec["changes"][a + "-" + b] = {
                    key: compare(rows, key, a, b) for key in ["f1", "brier"]
                }
        result[f'{n}_{"turn" if turn else "line"}'] = rec
    return result


def summary():
    shifts = read("expanded_shift")
    for x, y in zip(shifts, read("turn_control"), strict=True):
        assert all(x[k] == y[k] for k in ["n", "k", "u", "turn", "tile"])
        x["scores"].update(y["scores"])
    d = dict(
        pairs=paired(),
        matched=aggregate(read("expanded_study")),
        shift=aggregate(shifts),
    )
    (OUT / "expanded_summary.json").write_text(json.dumps(d, indent=2) + "\n")
    return d


def blocks(d):
    fig, axes = panels(["1 ms per scene", "4 ms per scene", "512 sweeps"])
    for ax, budget in zip(axes, [1, 4, "fixed"]):
        for j, (m, label, color) in enumerate(
            [
                ("previous", "Previous Gibbs", grey),
                ("single", "Single, fused", blue),
                ("greedy", "Greedy pairs", rust),
                ("learned", "Learned pairs", teal),
            ]
        ):
            ax.bar(
                np.arange(2) + (j - 1.5) * 0.18,
                [d[f"{n}_{budget}"][m][1] * 1e6 for n in [16, 32]],
                0.175,
                color=color,
                label=label,
            )
        ax.set(
            xticks=[0, 1],
            xticklabels=["16", "32"],
            xlabel="Injected bubbles",
            ylabel="Endpoint error × 10⁶",
        )
    output(fig, axes[0], "local_pairs")


def matched(d):
    fig, axes = panels(["Endpoint F1 (%)", "Brier score", "Missing links: mass (%)"])
    for ax, metric in zip(axes, ["f1", "brier", "recall_missing"]):
        for j, (m, label, color) in enumerate(
            [
                ("old", "Frozen 33", grey),
                ("coarse", "Retrained 33-grid", blue),
                ("plain", "Retrained 65", navy),
                ("boost", "Weighted 65", teal),
                ("independent", "Independent 65", rust),
            ]
        ):
            ax.bar(
                np.arange(2) + (j - 2) * 0.155,
                [v[m][metric] * (1 if metric == "brier" else 100) for v in d.values()],
                0.15,
                color=color,
                label=label,
            )
        ax.set(xticks=[0, 1], xticklabels=["16", "32"], xlabel="Injected bubbles")
    output(fig, axes[0], "expanded_study")


def shifted(d):
    fig, axes = panels(["Endpoint F1 (%)", "Brier score", "Missing links: mass (%)"])
    for ax, metric in zip(axes, ["f1", "brier", "recall_missing"]):
        for m, label, color, marker in [
            ("old", "Frozen 33", grey, "o"),
            ("boost", "Weighted 65", teal, "s"),
            ("dense", "193 straight", blue, "^"),
            ("arcs", "193 incl. arcs", rust, "D"),
        ]:
            y = np.array([v[m][metric] for v in d.values()]) * (
                1 if metric == "brier" else 100
            )
            for i in [0, 2]:
                ax.plot(
                    [i, i + 1],
                    y[i : i + 2],
                    marker=marker,
                    color=color,
                    lw=1.6,
                    ms=5,
                    label=label if not i else None,
                )
        ax.set(
            xticks=range(4),
            xticklabels=["Line", "Turn"] * 2,
            xlabel="32 bubbles             48 bubbles",
            xlim=(-0.24, 3.24),
        )
        ax.axvline(1.5, color="#d4dce7", ls="--", lw=1)
    output(fig, axes[0], "turn_control")


if __name__ == "__main__":
    d = summary()
    blocks(d["pairs"])
    matched(d["matched"])
    shifted(d["shift"])
