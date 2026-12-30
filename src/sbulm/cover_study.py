"""Reproduce the controlled cover experiment and track-free masked density."""

import json
from pathlib import Path
import sys
import torch
import numpy as np
from . import cover_process as cp, cover_scores as cs, blind_field as field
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

MODES = ("faint", "switch", "scramble")
TEST = field.iq.TEST


def train(train_rows, dev):
    def learn(kinds):
        nets = {k: cp.fit(train_rows, k) for k in kinds}
        return nets, cp.fit_gate(dev, nets)

    kinds = ("motion", "static", "joint")
    local = learn(kinds)
    for g, _, _ in train_rows + dev:
        cp.lookahead(g)
    nets, gate = learn((*kinds, "amplitude"))
    return local, (nets, gate, cp.fit_gate(dev, nets, "amplitude"))


def movie(code, get, local, state):
    nets, gate, amp = state
    results = {}
    for mode in MODES:
        rows = get(code, mode)
        if mode == "faint":
            results["local"] = cs.study(rows, *local, 10600 + code)
        for g, _, _ in rows:
            cp.lookahead(g)
        results[mode] = cs.study(
            rows, nets, gate, 10600 + code, compare=mode == "faint", ampfit=amp
        )
    return results


def by_mouse(rows, mode, name, metric):
    return average(rows, lambda r: np.mean([v[name][metric] for v in r[mode].values()]))


def native(rows, name, metric):
    return average(rows, lambda r: r["scores"][name][metric])


def describe(d):
    idx = np.random.default_rng(107).integers(0, len(d), (10000, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return dict(delta=d.mean(), lower=lo, upper=hi, lower_on=int((d < 0).sum()))


def intervals(rows, raw):
    out = {}

    def diff(label, a, b):
        out[label] = describe(a - b)

    for mode in MODES:

        def v(name, metric):
            return by_mouse(rows, mode, name, metric)

        for name, ref in [
            ("gate", "motion"),
            ("gate", "fixed"),
            ("gate", "joint"),
            ("phase", "amplitude"),
            ("joint", "static"),
        ]:
            for metric in ("nll", "joint", "two"):
                diff(
                    "_".join([mode, name, ref, metric]), v(name, metric), v(ref, metric)
                )
        if mode == "faint":
            for metric in ("joint", "two", "count_mae", "brier", "sharp"):
                diff("gate_lift_" + metric, v("gate", metric), v("lift_iq", metric))
                diff(
                    "gate_local_" + metric,
                    v("gate", metric),
                    by_mouse(rows, "local", "gate", metric),
                )
            for name in ("dependence", "phase_dependence"):
                for metric in ("joint", "two", "diversity"):
                    diff(
                        name + "_" + metric,
                        v(name, metric + "_direct"),
                        v(name, metric + "_relift"),
                    )
                    diff(
                        name + "_shuffle_" + metric,
                        v(name, metric + "_direct"),
                        v(name, metric + "_shuffle"),
                    )
    for base in ("single", "ridge", "background"):
        for metric in ("peaks", "nmse", "nll", "peak_nll"):
            diff(
                "mixture_" + base + "_" + metric,
                native(raw, "mixture", metric),
                native(raw, base, metric),
            )
    return out


def write(rows, raw, local, state):
    nets, gate, amp = state

    def weights(nets):
        return {
            k: {s: v.tolist() for s, v in net.state_dict().items()}
            for k, net in nets.items()
        }

    obj = dict(
        draws=32,
        train=[10, 11],
        validation=12,
        movies=rows,
        masked=raw,
        paired=intervals(rows, raw),
        models=dict(
            experts=weights(nets),
            local=weights(local[0]),
            gate=gate,
            amplitude_gate=amp,
            local_gate=local[1],
        ),
    )
    (OUT / "cover_study.json").write_text(
        json.dumps(obj, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )
    charts(rows, raw)


def main(root):
    torch.set_num_threads(1)
    acquire(root)
    prior = json.loads((OUT / "gap_transfer.json").read_text())
    phase = {k: np.asarray(v) for k, v in prior["native"]["weights"].items()}

    def get(code, mode="faint"):
        return cp.scenes(root, code, phase, mode, 2 if code < 12 else 1)

    local, state = train(get(10) + get(11), get(12) + get(12, "scramble"))
    rows = {str(i): movie(i, get, local, state) for i in TEST}
    raw = {str(i): field.run(root, i) for i in TEST}
    write(rows, raw, local, state)


def pairplot(ax, x, y, labels):
    for a, b in zip(x, y):
        ax.plot([0, 1], [a, b], color="#b1bdca", lw=1.2, marker="o", markersize=3.5)
    ax.plot([0, 1], [np.mean(x), np.mean(y)], lw=2.6, color=teal, marker="o")
    ax.set(xticks=[0, 1], xticklabels=labels, xlim=(-0.27, 1.27))
    ax.set_xlabel("Eight mice  /  mean in green", fontsize=9, color=grey)


def charts(rows, raw):
    def v(name, key, mode="faint"):
        return by_mouse(rows, mode, name, key)

    fig, (a, b, c) = panels(
        [
            "Whole-cover score ↓",
            "Two links, fixed marginals ↓",
            "Distinct covers per 32 draws",
        ]
    )
    for i, (name, label, color) in enumerate(
        [("lift_iq", "Birkhoff + IQ", grey), ("gate", "Sequential + IQ gate", teal)]
    ):
        z = [
            average(rows, lambda row: row["faint"][k][name]["joint"]).mean()
            for k in ("4", "8")
        ]
        a.bar(np.arange(2) + (i - 0.5) * 0.34, z, width=0.32, label=label, color=color)
    a.set(xticks=[0, 1], xticklabels=["4 sources", "8 sources"])
    for ax, key, scale in [(b, "two", 1), (c, "diversity", 32)]:
        z = np.stack(
            [
                scale * v("dependence", key + "_" + s)
                for s in ("relift", "shuffle", "direct")
            ]
        )
        ax.plot(z, color="#b1bdca", lw=1.2, marker="o", ms=3)
        ax.plot(z.mean(1), lw=2.6, color=teal, marker="o")
        ax.set(
            xticks=[0, 1, 2],
            xticklabels=["Greedy", "Swapped", "Direct"],
            xlim=(-0.25, 2.25),
        )
        ax.set_xlabel("Eight mice  /  mean in green", fontsize=9, color=grey)
    output(fig, a, "sequential_covers")
    fig, (a, b, c) = panels(
        [
            "Log loss per decision ↓",
            "Mean IQ weight (%)",
            "Phase with amplitude retained",
        ]
    )
    for name, label, color in [
        ("joint", "Always IQ", rust),
        ("motion", "Motion", grey),
        ("fixed", "Half IQ", blue),
        ("gate", "Learned IQ weight", teal),
    ]:
        a.plot(
            [v(name, "nll", m).mean() for m in MODES],
            marker="o",
            lw=2,
            color=color,
            label=label,
        )
    for idx, (name, col) in enumerate([("use", teal), ("phase_use", navy)]):
        b.bar(
            np.arange(3) + 0.34 * (idx - 0.5),
            [100 * v(name, "mean", m).mean() for m in MODES],
            width=0.33,
            color=col,
            label=["IQ", "Phase only"][idx],
        )
    b.legend(frameon=False, fontsize=8)
    d = (
        np.stack([v("phase", "nll", m) - v("amplitude", "nll", m) for m in MODES])
        * 1000
    )
    c.axhline(0, lw=1, color=grey)
    c.plot(d, color="#c2cbd5", lw=1)
    c.plot(d.mean(1), color=navy, lw=2.3, marker="o")
    c.set_xlabel("Δ log loss vs amplitude (millinats) ↓", fontsize=9, color=grey)
    for ax in (a, b, c):
        ax.set(xticks=[0, 1, 2], xticklabels=["Resampled", "Switching", "Random"])
    output(fig, a, "phase_selection")
    fig, (a, b, c) = panels(
        [
            "Masked IQ log loss (nats) ↓",
            "Peak NMSE change (×1000)",
            "All-pixel NMSE change (×1000)",
        ]
    )
    pairplot(
        a,
        native(raw, "single", "nll"),
        native(raw, "mixture", "nll"),
        ["One Gaussian", "Mixture"],
    )
    for ax, key in [(b, "peaks"), (c, "nmse")]:
        ax.axhline(0, lw=1, color=grey)
        delta = 1000 * (native(raw, "mixture", key) - native(raw, "ridge", key))
        ax.bar(np.arange(13, 21), delta, color=[teal if x < 0 else rust for x in delta])
        ax.set(xticks=np.arange(13, 21), xlabel="Mouse")
    for col, label in [
        (teal, "Lower error than ridge"),
        (rust, "Higher error than ridge"),
    ]:
        b.plot([], [], linestyle="none", marker="s", color=col, label=label)
    output(fig, b, "blind_field")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
