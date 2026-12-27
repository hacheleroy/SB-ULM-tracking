"""Score complete directional passes, discarding any over-budget sweep."""

from pathlib import Path
import sys, json
import torch
import numpy as np
import matplotlib.pyplot as plt
from .association_bridge import OUT, interval

TAGS = ["Pairs", "Dense", "Random", "Ranked", "WarmPairs", "WarmBlocks", "MAP"]


def probabilities(h):
    return torch.nn.functional.one_hot(h, 16).float().mean(2)


def select(run, key, budget):
    accepted = [h for t, h, _ in run[key] if t <= budget]
    return (accepted[-1] if accepted else run["init"]), len(accepted)


def stats(p, q, ids, vis):
    z = p[:, -1]
    target = ids[:, -1]
    acc = (z.argmax(-1) == target).float()
    c = z.max(-1).values
    ece = sum(
        abs(((acc - c) * ((10 * c).long().clamp_max(9) == i)).mean()) for i in range(10)
    )
    brier = (z - torch.nn.functional.one_hot(target, z.shape[-1])).square().sum(-1)
    tv = 0.5 * abs(p - q).sum(-1)
    byscene = torch.stack([acc.mean(1), brier.mean(1), tv[:, -1].mean(1)], 1).numpy()
    return (
        dict(
            accuracy=acc.mean().item(),
            brier=brier.mean().item(),
            confidence=c.mean().item(),
            ece=ece.item(),
            endpoint_tv=tv[:, -1].mean().item(),
            visible_tv=((tv * vis).sum() / vis.sum()).item(),
        ),
        byscene,
    )


def main(folder):
    def load(s):
        return [
            torch.load(folder / f"{s}{i}.pt", weights_only=True) for i in range(14, 20)
        ]

    rows = load("warm")
    ref = probabilities(torch.cat(load("ref16_"))[:, None])
    target = torch.cat([r["truth"] for r in rows])[:, None]
    report = {
        "ranking": json.loads((folder / "screen16.json").read_text()),
        "seconds_by_sweep": {k: [[x[0] for x in r[k]] for r in rows] for k in TAGS},
    }
    for b in [0, 1, 2, 3, 4, 5, 6, "pair"]:
        report[b] = {}
        for key in TAGS:
            samples = [
                select(r, key, b) if b != "pair" else (r[key][1][1], 2) for r in rows
            ]
            q = probabilities(torch.cat([x[0] for x in samples])[:, None])
            m, x = stats(q, ref, target, torch.ones_like(target, dtype=torch.bool))
            if key == "Pairs":
                baseline = x
            m.update(
                delta_vs_pairs_acc_brier_tv=interval(x, baseline),
                sweeps=[x[1] for x in samples],
                per_scene_acc_brier_tv=x.tolist() if b in (6, "pair") else None,
            )
            if key == "Dense":
                dense = x
            if key == "Random":
                random = x
            if key == "WarmPairs":
                warm = x
            if key in ("WarmBlocks", "MAP"):
                m["vs_warm_pairs"] = interval(x, warm)
            if key == "Ranked":
                m["vs_dense"] = interval(x, dense)
                m["vs_random"] = interval(x, random)
            if b in (0, 3, 6, "pair"):
                print(
                    b,
                    key,
                    *[
                        round(m[t], 4)
                        for t in ("accuracy", "brier", "ece", "endpoint_tv")
                    ],
                    m["sweeps"],
                )
            report[b][key] = m
    (OUT / "budget16.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.3), layout="constrained")
    for tag, color, name in zip(
        TAGS,
        ["#344c70", "#cb7133", "#91477c", "#008675", "#2791c5", "#43377a", "#9e583c"],
        [
            "Pairs",
            "All cycles",
            "Random blocks",
            "Learned blocks",
            "MAP + pairs",
            "MAP + blocks",
            "MAP only",
        ],
    ):
        for a, k, title in zip(
            ax,
            ["brier", "endpoint_tv", "sweeps"],
            [
                "A   Final Brier score",
                "B   TV to finite reference",
                "C   Completed sweeps",
            ],
        ):
            a.plot(
                range(7),
                [np.mean(report[b][tag][k]) for b in range(7)],
                color=color,
                label=name,
                marker="o",
                ms=4,
            )
            a.set_xlabel("CPU seconds per batch")
            a.set_title(title, fontsize=11)
            a.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        frameon=False,
        fontsize=9,
        ncol=4,
        loc="outside lower center",
    )
    fig.savefig(OUT / "budget16.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
