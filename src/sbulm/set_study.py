"""Controlled association and independent ULTRA-SR identity checks."""

import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from . import utility_cover as law, echo_law, turnover, magnitude_cover as mc
from .cover_study import TEST, describe
from .gap_transfer import (
    acquire,
    average,
    OUT,
    panels,
    output,
    navy,
    grey,
    teal,
    rust,
    blue,
)

MODES = ("faint", "switch", "scramble", "turnover")


def train(root):
    data = {
        (code, m): law.prepare(echo_law.data(root, code, m))
        for code in (10, 11)
        for m in ("faint", "turnover", "scramble", "turnover_random")
    }
    nominal = data[10, "faint"] + data[11, "faint"]
    models = [law.train(nominal, k) for k in (0, 1)]
    dev = law.prepare(
        [
            r
            for mode in ("faint", "scramble")
            for r in echo_law.data(root, 12, mode)
            if r[2] in (4, 8)
        ]
    )
    grid = law.tune(dev, models)
    mixed = turnover.train(sum(data.values(), []))
    gate = turnover.lifetime_fit(nominal, data[10, "turnover"] + data[11, "turnover"])
    return models, grid, mixed, gate


def controlled(root, code, state):
    models, grid, mixed, gate = state
    result = {}
    for mode in MODES:
        raw = echo_law.data(root, code, mode)
        if mode == "faint":
            result["order"] = law.check_order(
                [g for g in raw if g[2] in (4, 8)], models
            )
        rows = law.prepare(raw)
        primary = law.evaluate(rows, models, grid, code)
        refit = turnover.test(rows, mixed, code)
        adaptive = turnover.adaptive(rows, models, mixed, gate, code)
        result[mode] = combine(primary, refit, adaptive)
    return result


def combine(a, b, c):
    return {
        k: dict(**a[k], **{"mixed_" + key: val for key, val in b[k].items()}, **c[k])
        for k in a
    }


def vector(rows, mode, name, key, levels="48"):
    return average(rows, lambda r: np.mean([r[mode][k][name][key] for k in levels]))


def pool(report, name, metric):
    return np.array([report["summary"][name + "_" + str(i)][metric] for i in range(3)])


def write(rows, ultra, state):
    models, grid, mixed, gate = state
    old = json.loads((OUT / "cover_study.json").read_text())["movies"]
    paired = {}
    for mode in MODES:
        for metric in ("joint", "two", "count_mae"):

            def value(name):
                if name == "sequential":
                    return vector(old, mode, "gate", metric)
                return vector(rows, mode, name, metric)

            for name, ref in [
                ("adaptive", "motion"),
                ("adaptive_echo", "adaptive"),
                ("mixed_learned", "mixed_shuffle"),
                ("tempered", "motion"),
                ("mixed_learned", "mixed_iq"),
                ("motion", "sequential"),
            ]:
                if ref == "sequential" and mode == "turnover":
                    continue
                paired["_".join([mode, metric, name, ref])] = describe(
                    value(name) - value(ref)
                )
    weights = [
        dict(coef={s: v.tolist() for s, v in net.state_dict().items()}, count=w)
        for net, w in [*models, *mixed]
    ]
    obj = dict(
        draws=32,
        train=[10, 11],
        dev=12,
        grid=grid,
        paired=paired,
        movies=rows,
        ultra=ultra,
    )
    for name, d in [
        ("set_study", obj),
        (
            "set_weights",
            dict(
                models=weights,
                gate=gate,
                order=["motion", "iq", "mixed_motion", "mixed_iq", "mixed_learned"],
            ),
        ),
    ]:
        (OUT / (name + ".json")).write_text(
            json.dumps(
                d, allow_nan=False, default=lambda x: x.tolist(), separators=(",", ":")
            )
            + "\n"
        )
    charts(rows, ultra, old)


def charts(rows, ultra, old):
    fig, (a, b, c) = panels(
        ["Whole-cover score ↓", "Count MAE ↓", "Count MAE after lifetime shift ↓"]
    )
    for ax, metric in [(a, "joint"), (b, "count_mae")]:
        y = vector(old, "faint", "gate", metric)
        z = vector(rows, "faint", "motion", metric)
        ax.plot([0, 1], [y, z], color="#b1bfcb", lw=1, marker="o", ms=3)
        ax.plot([0, 1], [y.mean(), z.mean()], color=teal, lw=2.6, marker="o")
        ax.set(xticks=[0, 1], xticklabels=["Sequential", "Global"], xlim=(-0.25, 1.25))
    for idx, (name, col, label) in enumerate(
        [
            ("motion", grey, "Original training"),
            ("mixed_iq", blue, "Mixed lifetimes + IQ"),
            ("adaptive", teal, "Adaptive mixture"),
        ]
    ):
        c.bar(
            np.arange(2) + 0.265 * (idx - 1),
            [vector(rows, m, name, "count_mae").mean() for m in ("faint", "turnover")],
            width=0.25,
            color=col,
            label=label,
        )
    c.set(xticks=[0, 1], xticklabels=["Original", "Shorter lives"])
    output(fig, c, "set_counts")
    fig, (a, b, c) = panels(
        [
            "Whole-cover score ↓",
            "Learned likelihood effect",
            "Learned vs shuffled evidence",
        ]
    )
    for idx, (name, col, label) in enumerate(
        [
            ("motion", grey, "Geometry"),
            ("tempered", teal, "+ 0.1 × log ratio"),
            ("unit", rust, "+ full log ratio"),
        ]
    ):
        a.bar(
            np.arange(2) + 0.265 * (idx - 1),
            [vector(rows, m, name, "joint").mean() for m in ("faint", "scramble")],
            width=0.25,
            color=col,
            label=label,
        )
    a.set(xticks=[0, 1], xticklabels=["Resampled", "Random phase"])
    for ax, ref in [(b, "mixed_iq"), (c, "mixed_shuffle")]:
        ax.axhline(0, lw=1, color=grey)
        for i, m in enumerate(MODES):
            d = describe(
                1000
                * (
                    vector(rows, m, "mixed_learned", "joint")
                    - vector(rows, m, ref, "joint")
                )
            )
            ax.vlines(i, d["lower"], d["upper"], color=blue, lw=2)
            ax.scatter(i, d["delta"], color=navy, s=32)
        ax.set(xticks=np.arange(4), xticklabels=["Base", "Switch", "Random", "Short"])
        ax.set_xlabel("Δ score × 1000   /   lower is better", fontsize=9, color=grey)
    output(fig, a, "echo_ablation")
    fig, (a, b, c) = panels(
        [
            "Identity F1 at 32 frames (%)",
            "Identity F1 at 32 frames (%)",
            "Link Brier score ↓",
        ]
    )
    for ax, k in [(a, "1"), (b, "2")]:
        for i, (name, label, col) in enumerate(
            [
                ("ordered", "Greedy", grey),
                ("joint", "Global", navy),
                ("echo", "Global + echo", rust),
                ("density", "Degree correction", blue),
                ("density_echo", "Degree + echo", teal),
            ]
        ):
            z = pool(ultra[k], name, "f32") * 100
            ax.vlines(i, z.min(), z.max(), color=col, lw=2)
            ax.scatter(i, z.mean(), color=col, label=label, s=45)
            if k == "1":
                c.bar(
                    np.arange(2) + 0.18 * (i - 2),
                    [pool(ultra[h], name, "brier").mean() for h in ("1", "2")],
                    width=0.17,
                    color=col,
                )
        ax.set(xticks=[], xlim=(-0.6, 4.6))
        ax.set_xlabel(
            ("2.84 MHz   /   40 ms" if k == "1" else "7.24 MHz   /   600 ms")
            + " per block",
            fontsize=9,
            color=grey,
        )
    c.set(xticks=[0, 1], xticklabels=["2.84 MHz", "7.24 MHz"])
    output(fig, a, "utility_ultra")


def main(mouse, root):
    torch.set_num_threads(1)
    acquire(mouse)
    state = train(mouse)
    movies = {str(code): controlled(mouse, code, state) for code in TEST}
    with tempfile.TemporaryDirectory() as folder:
        fn = mc.compile_solver(folder)
        ultra = {str(k): mc.run(mc.graphs(root, k), k, fn) for k in (1, 2)}
    write(movies, ultra, state)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
