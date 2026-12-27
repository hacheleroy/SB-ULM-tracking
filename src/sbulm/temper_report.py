"""Separate the effect of three updates from the temperature path."""

import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .mode_report import summarize, interval, OUT
from .tempered_cut import NAMES, BUDGET
from .exact_temper import study


def report(folder):
    rows = [
        torch.load(folder / f"temper{i}.pt", weights_only=True) for i in range(14, 20)
    ]
    y = torch.cat([r["truth"] for r in rows])
    base = summarize(torch.cat([r["start"] for r in rows]), y)
    result = dict(
        schedule=json.loads((folder / "schedule.json").read_text()),
        start=base,
        budget=BUDGET,
    )
    result["exact_four"] = study()
    print("initial", base["brier"])
    for key in ["three", "timed"]:
        res = {}
        for name in NAMES:
            counts = [
                3 if key == "three" else sum(x[0] <= BUDGET for x in r[name])
                for r in rows
            ]
            assert min(counts) > 0
            last = [r[name][n - 1] for r, n in zip(rows, counts)]
            total = sum(counts) * 144 * 127
            changed = sum(sum(a[2] for a in r[name][:n]) for r, n in zip(rows, counts))
            a = summarize(torch.cat([x[1] for x in last]), y)
            a.update(
                passes=counts,
                cpu=[x[0] for x in last],
                cuts=total,
                changes=changed,
                rate=changed / total,
            )
            if last[0][3] is not None:
                bins = sum(x[3] for x in last)
                assert bins.sum() == total and bins[1:].sum() == changed
                a.update(
                    sizes=bins.tolist(),
                    four_plus=int(bins[4:].sum()),
                    large_rate=float(bins[4:].sum() / total),
                )
            if name in ("Triple", "Temper"):
                a.update(changed_proposals=sum(x[4] for x in last))
                a["accept_given_change"] = changed / a["changed_proposals"]
            res[name] = a
        for name, a in res.items():
            a["temper_minus_method_95"] = interval(
                np.array(res["Temper"]["scene_brier"]), np.array(a["scene_brier"])
            )
            print(
                key,
                name,
                [round(a[k], 6) for k in ["brier", "accuracy", "rate", "ece"]],
                a["passes"],
                round(np.mean(a["cpu"]), 3),
                a.get("four_plus"),
                a.get("accept_given_change"),
                np.round(a["temper_minus_method_95"], 5),
            )
        result[key] = res
    (OUT / "tempered_cut.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.65), layout="constrained")
    fit = result["schedule"]
    for i, v in enumerate(np.array(fit["rewards"]).T):
        ax[0].plot(fit["options"], v, "o-", label="Q" + str(i + 1), ms=4)
    ax[0].legend(ncol=2, frameon=False, fontsize=8)
    ax[0].set(
        xlabel="Minimum inverse temperature", ylabel="Mean accepted squared distance"
    )
    colors = ["#314d76", "#c77632", "#00857a", "#884474", "#666666"]
    for j, name in enumerate(NAMES):
        a = result["three"][name]
        if j in (1, 2, 3):
            ax[1].bar(
                np.arange(3) + 0.24 * (j - 2),
                100
                * np.array([a["sizes"][2], a["sizes"][3], a["four_plus"]])
                / a["cuts"],
                0.23,
                label=name,
                color=colors[j],
            )
        ax[2].plot(
            [0, 1],
            [a["brier"], result["timed"][name]["brier"]],
            "o-",
            label=name,
            color=colors[j],
        )
    ax[1].set(
        xticks=range(3),
        xticklabels=["2", "3", "4+"],
        xlabel="Reassigned identities",
        ylabel="Percent of cuts",
        yscale="log",
    )
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].set(
        xlim=(-0.25, 1.25),
        xticks=[0, 1],
        xticklabels=["3 passes", "5 CPU s"],
        ylabel="Brier score",
    )
    ax[2].legend(
        frameon=False,
        fontsize=7,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
    )
    for a, title in zip(
        ax,
        ["A   Training by ambiguity", "B   Accepted changes", "C   Endpoint identity"],
    ):
        a.set_title(title, weight="bold", fontsize=11, loc="left")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "tempered_cut.png", dpi=165)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
