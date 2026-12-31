"""Summaries and figures from archived multi-anchor, calibration and RCA runs."""

import json
import numpy as np
from .retention_law import read, OUT
from .gap_transfer import average, panels, output, teal, grey, rust, blue, navy
from .rca_pulse import F


def aggregate():
    raw = read("collective_check")["rows"]
    bench = {}
    for n in [3, 5, 8]:
        data = [r for r in raw if r["seeds"] == n]
        bench[n] = {}
        for name in ["plain", "pair", "learned"]:
            bench[n][name] = dict(
                groups=len(data),
                acceptance=np.mean([r["full"][name]["acceptance"] for r in data]),
                cpu_ms=np.mean([r["full"][name]["ms"] for r in data]),
                error=np.mean([r["binary"][name]["error"] for r in data], 0).tolist(),
            )
    models = {}
    diffs = {}
    ix = np.random.default_rng(134).integers(8, size=(10000, 8))
    for prefix, file in [
        ("conditional", "path_calibration"),
        ("free", "free_training"),
    ]:
        raw = read(file)
        rows = {}
        for m in raw["13"]:
            rows[m] = {
                k: average(raw, lambda d: d[m][k])
                for k in ["brier", "binary", "ece", "pred", "truth", "f1", "gap"]
            }
            models[prefix + "_" + m] = {
                key: v.mean(0).tolist() for key, v in rows[m].items()
            }
        for m in ["joint", "survival"]:
            diffs[prefix + "_" + m] = {}
            for key in ["brier", "f1", "ece"]:
                d = (rows[m + "_calibration"][key] - rows[m + "_likelihood"][key])[
                    :, -1
                ]
                diffs[prefix + "_" + m][key] = dict(
                    per_mouse=d.tolist(),
                    mean=d.mean(),
                    ci=np.quantile(d[ix].mean(1), [0.025, 0.975]).tolist(),
                )
    raw = read("rca_pulse")["rows"]
    pulse = {}
    for tau in [1, 8]:
        pulse[tau] = {}
        for lag in [0.25, 0.5, 1, 2, 4, 8]:
            rows = [r for r in raw if r["tau"] == tau and r["delay"] == lag]
            assert len(rows) == 12
            pulse[tau][lag] = {
                m: {
                    key: np.mean([r[m][key] for r in rows])
                    for key in ["accuracy", "brier"]
                }
                for m in [
                    "moving",
                    "frozen",
                    "offset",
                    "narrow",
                    "pulse_error",
                    "coherent",
                ]
            }
    report = dict(bridge=bench, training=models, contrasts=diffs, pulse=pulse)
    (OUT / "collective_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return bench, models, pulse


def bridge_plot(d):
    fig, (a, b, c) = panels(["Acceptance (%)", "Squared error × 1000", "CPU time (ms)"])
    for j, (k, name, color) in enumerate(
        [
            ("plain", "Direct MH", grey),
            ("pair", "Pairwise pool + MH", teal),
            ("learned", "Learned pool + MH", rust),
        ]
    ):
        x = np.arange(3) + 0.25 * (j - 1)
        r = [d[n][k] for n in [3, 5, 8]]
        a.bar(x, [100 * z["acceptance"] for z in r], 0.24, color=color, label=name)
        b.bar(x, [1000 * z["error"][-1] for z in r], 0.24, color=color)
        c.bar(x, [z["cpu_ms"] for z in r], 0.24, color=color)
    for ax in [a, b, c]:
        ax.set(xticks=range(3), xticklabels=[3, 5, 8], xlabel="Starting detections")
    output(fig, a, "collective_check")


def calibration_plot(d):
    fig, axes = panels(
        ["Identity Brier", "Return calibration error (%)", "Endpoint F1 (%)"]
    )
    for m, name, col in [
        ("survival_likelihood", "Magnitude, likelihood", grey),
        ("survival_calibration", "Magnitude, calibrated loss", teal),
        ("joint_likelihood", "IQ, likelihood", rust),
        ("joint_calibration", "IQ, calibrated loss", blue),
    ]:
        for ax, k, mult in zip(axes, ["brier", "ece", "f1"], [1, 100, 100]):
            ax.plot(
                range(4),
                np.array(d["conditional_" + m][k]) * mult,
                "o-",
                label=name,
                color=col,
                ms=4,
            )
            ax.set(xticks=range(4), xticklabels=[4, 8, 16, 32], xlabel="Native frames")
    output(fig, axes[0], "path_calibration")


def pulse_plot(d):
    fig, (a, b, c) = panels(
        ["Pulsed return, one source", "Short memory (1 ms)", "Long memory (8 ms)"]
    )
    trace = read("rca_pulse")
    z = np.array(trace["trace_real"]) + 1j * np.array(trace["trace_imag"])
    env = np.sqrt((abs(z) ** 2).sum(-1))
    a.imshow(
        env,
        aspect="auto",
        origin="lower",
        extent=(-0.5 / np.diff(F)[0], 0.5 / np.diff(F)[0], 0.5, 13.5),
        cmap="viridis",
    )
    a.grid(False)
    a.set(xlabel="Baseband time (µs)", ylabel="Pair number", yticks=[1, 4, 7, 10, 13])
    for ax, tau in [(b, 1), (c, 8)]:
        for name, label, col in [
            ("moving", "Motion known", teal),
            ("frozen", "No inter-shot motion", rust),
            ("coherent", "Perfect coherence assumed", grey),
            ("narrow", "Narrowband aperture", blue),
        ]:
            ax.plot(
                range(6),
                [r[name]["brier"] for r in d[tau].values()],
                "o-",
                color=col,
                label=label,
                ms=4,
            )
        ax.axhline(0.25, color=navy, ls=":", lw=1)
        ax.set(
            xticks=range(6),
            xticklabels=[".25", ".5", "1", "2", "4", "8"],
            xlabel="Delay (ms)",
            ylim=(0.05, 0.41),
            ylabel="Routing Brier",
        )
    output(fig, b, "rca_pulse")


if __name__ == "__main__":
    b, c, r = aggregate()
    bridge_plot(b)
    calibration_plot(c)
    pulse_plot(r)
