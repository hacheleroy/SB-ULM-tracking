"""Paired localization sensitivity, including off-grid levels and a noise oracle."""

from pathlib import Path
import json, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from . import learned_sweep
from .association_bridge import (
    OUT,
    phases,
    paths,
    simulate,
    correct,
    sweep,
    evaluate,
    interval,
    NOISE,
)

MICE = (14, 15, 16)
LEVELS = [0.115, 0.13, 0.16]


def check(folder, m):
    params = json.loads((folder / "motion_fit.json").read_text())
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    w = torch.Tensor([0.5, 0.5, 1.0, 6.66, 0.5])
    pool, _ = phases(np.load(folder / f"iq{m}.npy"), 3)
    results = {}
    for sd in LEVELS:
        # Repeat the original double-noise panel. Use independent scenes off-grid.
        seed = 12000 + m * 200 + 128 if sd == 0.13 else 77000 + m
        size = 32 if sd == 0.13 else 16
        obs, vis, ids = simulate(seed, size, 128, pool)
        obs[..., :2] += (
            vis[..., None]
            * torch.randn(
                obs[..., :2].shape,
                generator=torch.Generator().manual_seed(
                    882 + m if sd == 0.13 else 543 + m
                ),
            )
            * np.sqrt(sd**2 - 0.065**2)
        )
        h = paths(obs, vis, theta)
        init = correct(obs, vis, h, w)
        nominal = learned_sweep.R
        try:
            learned_sweep.R = sd**2
            oracle = correct(obs, vis, h, w)
        finally:
            learned_sweep.R = nominal
        row = {}
        row["Kalman"], _ = evaluate(init, vis, ids)
        row["Tuned"], base = evaluate(oracle, vis, ids)
        z = init
        rng = torch.Generator().manual_seed(910 + m)
        for t in range(8):
            z, estimate = sweep(obs, vis, z, params, rng, t % 2 == 1)
            if t not in [3, 7]:
                continue
            stats, x = evaluate(z, vis, ids)
            stats.update(noise=estimate, delta95_vs_tuned=interval(x, base))
            row["Adaptive" + str((t + 1) // 2)] = stats
        print(m, sd, [round(r["final_accuracy"], 3) for r in row.values()], flush=True)
        results[str(sd)] = row
    (folder / f"offgrid{m}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


def report(folder):
    main = {m: json.loads((folder / f"bridge{m}.json").read_text()) for m in MICE}
    extra = {m: json.loads((folder / f"offgrid{m}.json").read_text()) for m in MICE}
    for m in MICE:
        assert (
            main[m]["0.13"]["Adaptive2"]["final_accuracy"]
            == extra[m]["0.13"]["Adaptive2"]["final_accuracy"]
        )
    result = dict(
        motion=json.loads((folder / "motion_fit.json").read_text()),
        main=main,
        controls=extra,
    )
    (OUT / "association_bridge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for a, key, title in zip(
        ax[:2],
        ["final_accuracy", "final_brier"],
        ["A   Final identity accuracy", "B   Final Brier score"],
    ):
        for tag, label, c, marker in zip(
            ["Kalman", "Fixed1", "Adaptive1", "Adaptive2"],
            ["Kalman", "Fixed, 1 pair", "Adaptive, 1 pair", "Adaptive, 2 pairs"],
            ["#40597b", "#c17532", "#9276aa", "#007869"],
            ["o", "v", "s", "D"],
        ):
            a.plot(
                NOISE,
                [
                    np.mean([r[str(sd)][tag][key] for r in main.values()])
                    for sd in NOISE
                ],
                label=label,
                marker=marker,
                color=c,
            )
        a.set(title=title, xticks=NOISE, xlabel="Localization noise SD")
    for i, (tag, label, c) in enumerate(
        zip(
            ["Tuned", "Adaptive2", "Adaptive4"],
            ["Tuned Kalman", "2 pairs", "4 pairs"],
            ["#40597b", "#007869", "#a83f69"],
        )
    ):
        ax[2].bar(
            np.arange(3) + 0.25 * (i - 1),
            [
                np.mean([r[str(sd)][tag]["final_accuracy"] for r in extra.values()])
                for sd in LEVELS
            ],
            0.24,
            label=label,
            color=c,
        )
    ax[2].set(
        title="C   Sensitivity of accuracy",
        xticks=range(3),
        xticklabels=LEVELS,
        ylim=(0, 1.22),
        xlabel="Localization noise SD",
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    ax[2].legend(frameon=False, fontsize=8, ncols=2, loc="upper center")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(OUT / "association_bridge.png", dpi=150)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 3:
        check(folder, int(sys.argv[2]))
    else:
        report(folder)
