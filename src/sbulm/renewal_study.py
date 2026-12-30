"""Reproduce renewal, free global revision and contrastive IQ controls."""

import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from . import regime_study as rs, revise as rev
from .regime_study import rn, ce, MODES, KINDS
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
from .cover_study import describe, TEST


def fit(root):
    train = {}
    for i in (10, 11):
        for mode, rows in ce.data(root, i, ("faint", "turnover")):
            train.setdefault(mode, []).extend(rows)
    bank = [rn.estimate(train[m]) for m in ("faint", "turnover")]
    nets = {k: ce.learn(train["faint"] + train["turnover"], k) for k in KINDS}
    dev = []
    for m, rows in ce.data(root, 12, ("faint", "half", "turnover")):
        dev.extend(rs.prep(rows, bank, nets)[0])
    return bank, nets, rs.tune(dev), rs.likelihood_fit(dev)


def report(root, state, code):
    bank, nets, grid, weights = state
    result = {}
    for m, raw in ce.data(root, code, MODES):
        rows, life = rs.prep(raw, bank, nets)
        result[m] = dict(
            life=life,
            scores=rs.evaluate(rows, grid, code),
            tilt=rs.tilted(rows, weights, grid, code),
        )
    result["native"] = rn.native(root, code, bank)
    return result


def values(rows, m, kind, name, key):
    return average(rows, lambda v: v[m][kind][name][key])


def contrasts(rows):
    out = {}
    for kind, name, baseline in [
        ("scores", "full", "fixed"),
        ("scores", "full", "endpoint"),
        ("tilt", "all", "temperature"),
        ("tilt", "all", "all_shuffled"),
        ("tilt", "innovation", "temperature"),
    ]:
        for key in ("nll", "joint", "two", "count_mae"):
            diffs = []
            for mode in MODES:
                d = values(rows, mode, kind, name, key) - values(
                    rows, mode, kind, baseline, key
                )
                out["_".join([mode, kind, name, baseline, key])] = describe(d)
                diffs.append(d)
            out["_".join(["pooled", kind, name, baseline, key])] = describe(
                np.mean(diffs[:5], 0)
            )
    return out


def charts(rows, ultra):
    levels = MODES[:5]
    fig, (a, b, c) = panels(
        [
            "Inferred short-lived fraction",
            "Mean lifetime (frames)",
            "Native proxy log loss",
        ]
    )
    x = np.arange(5) * 25
    for ax, key, factor in [(a, "fraction", 100), (b, "span", 1)]:
        z = factor * np.stack(
            [average(rows, lambda r: np.mean(r[m]["life"][key])) for m in levels]
        )
        ref = (
            x
            if ax == a
            else np.array(
                [
                    average(rows, lambda r: r[m]["life"]["observed"]).mean()
                    for m in levels
                ]
            )
        )
        ax.plot(x, z, lw=0.85, color="#bbccda")
        ax.plot(x, ref, color=grey, ls="--", label="Injection reference")
        ax.plot(x, z.mean(1), color=teal, marker="o", lw=2, label="Inferred mean")
        ax.set(xticks=x, xlabel="Short-lived probability (%)")
    for name, key, color in [
        ("Fixed", "fixed", grey),
        ("Inferred", "nll", teal),
        ("Uniform", "uniform", navy),
    ]:
        v = average(rows, lambda r: r["native"][key])
        c.plot(range(13, 21), v, color=color, marker=".", label=name)
        c.text(20.25, v[-1], name, color=color, fontsize=8, va="center")
    c.set(xticks=np.arange(13, 21), xlim=(12.7, 22.7), xlabel="Mouse")
    output(fig, a, "renewal_lifetimes")
    fig, (a, b, c) = panels(
        [
            "2.84 MHz   /   Identity F1 (%)",
            "7.24 MHz   /   Identity F1 (%)",
            "7.24 MHz   /   F1 at 32 frames",
        ]
    )
    for ax, r in zip([a, b], ultra.values()):
        for name, label, col in [
            ("physical", "Physical stitching", grey),
            ("links", "Neural cover", blue),
            ("locked", "Adjacent links locked", rust),
            ("selected", "Global revision", teal),
        ]:
            ax.plot(
                [100 * r["summary"][name][str(h)]["f1"] for h in [1, 4, 8, 16, 32, 64]],
                marker="o",
                ms=4,
                color=col,
                label=label,
            )
        ax.set(
            xticks=range(6),
            xticklabels=[1, 4, 8, 16, 32, 64],
            xlabel="Frame lag",
            ylim=(0, 50),
        )
    for row in ultra["2"]["blocks"]:
        y = [row["rows"][k]["32"] for k in ("links", "selected")]
        c.plot(
            [0, 1],
            [200 * z[0] / (z[1] + z[2]) for z in y],
            marker="o",
            color=teal,
            lw=1.6,
        )
    c.set(
        xticks=[0, 1],
        xticklabels=["Neural cover", "Revision"],
        xlim=(-0.3, 1.3),
        xlabel="Four temporal blocks",
    )
    output(fig, a, "adjacent_revision")
    fig, (a, b, c) = panels(
        [
            "Competing links (nats)",
            "Extra log loss vs endpoints",
            "Effect of shuffling evidence",
        ]
    )
    for name, col, label in [
        ("temperature", grey, "Endpoint control"),
        ("all", teal, "Residual correction"),
        ("all_shuffled", rust, "Shuffled correction"),
    ]:
        a.plot(
            [values(rows, m, "tilt", name, "nll").mean() for m in levels],
            lw=2,
            color=col,
            marker="o",
            label=label,
        )
    a.set(xticks=np.arange(5), xticklabels=x, xlabel="Short-lived probability (%)")
    for ax, base in [(b, "temperature"), (c, "all_shuffled")]:
        ax.axhline(0, color=grey, lw=0.9)
        for idx, m in enumerate(MODES):
            d = describe(
                1000
                * (
                    values(rows, m, "tilt", "all", "nll")
                    - values(rows, m, "tilt", base, "nll")
                )
            )
            ax.vlines(idx, d["lower"], d["upper"], lw=2, color=teal)
            ax.scatter(idx, d["delta"], s=24, color=navy)
        ax.set(
            xticks=range(7),
            xticklabels=["0", "25", "50", "75", "100", "S", "R"],
            xlabel="Short (%) or phase stress   /   millinats",
        )
    output(fig, a, "contrastive_echo")


def save(state, rows, ultra):
    bank, nets, grid, ratio = state
    models = {
        k: {a: b.tolist() for a, b in v.state_dict().items()} for k, v in nets.items()
    }
    for name, obj in [
        (
            "renewal_study",
            dict(
                train=[10, 11],
                calibration=12,
                grid=grid,
                movies=rows,
                paired=contrasts(rows),
            ),
        ),
        ("renewal_models", dict(bank=bank, networks=models, ratio=ratio)),
        ("adjacent_revision", ultra),
    ]:
        (OUT / (name + ".json")).write_text(
            json.dumps(
                obj,
                allow_nan=False,
                separators=(",", ":"),
                default=lambda x: x.tolist(),
            )
            + "\n"
        )
    charts(rows, ultra)


def main(mouse, root):
    torch.set_num_threads(1)
    acquire(mouse)
    state = fit(mouse)
    movies = {str(code): report(mouse, state, code) for code in TEST}
    ultra = {}
    with tempfile.TemporaryDirectory() as folder:
        solver = rev.mc.compile_solver(folder)
        for k in (1, 2):
            prepared = rev.lr.u.prepare(root, k)
            block = rev.run(root, k, solver, prepared)
            block["longer"] = rev.longer(prepared, k, block["demo"][1], solver)
            ultra[str(k)] = block
    save(state, movies, ultra)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
