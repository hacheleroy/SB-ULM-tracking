"""Phase forecasting, multi-gap tracking and calibration experiments."""

from pathlib import Path
import sys, json
import numpy as np
from . import native_dynamics as nd, fragment_movies as fm, open_transport as ot
from .bridge_transfer import panels, output, navy, grey, teal, blue, rust, OUT

SPECS = [
    "motion",
    "amplitude",
    "hold",
    "drift",
    "ends",
    "full",
    "nll",
    "motion_nll",
    "hold_nll",
    "drift_nll",
    "ends_nll",
]
MODES = ["faint", "blackout", "scramble"]
METRICS = ["brier", "nll", "ece", "f1_1", "f1_2", "f1_3", "count_mae", "paths_mae"]


def acquire(root):
    nd.iq.rb.acquire(root)
    if not (root / "iq12.npy").exists():
        from . import mouse_iq

        sizes = mouse_iq.SIZES.copy()
        try:
            mouse_iq.SIZES[12] = 178547026909
            np.save(root / "iq12.npy", mouse_iq.read(12, root))
        finally:
            mouse_iq.SIZES.clear()
            mouse_iq.SIZES.update(sizes)


def average(rows, extract):
    return np.array(
        [
            np.mean(
                [
                    extract(row)
                    for k, row in rows.items()
                    if (15 if k == "25" else int(k)) == m
                ],
                axis=0,
            )
            for m in range(13, 21)
        ]
    )


def summarise(rows):
    rng = np.random.default_rng(1024)
    indices = rng.integers(0, 8, (10000, 8))
    out = {}
    for mode in [*MODES, "proxy"]:
        out[mode] = {}
        fields = METRICS if mode != "proxy" else ["brier", "f1"]

        def select(row, method):
            val = row[mode][method]
            if mode == "proxy":
                return [val[key] for key in fields]
            return np.mean([[x[key] for key in fields] for x in val.values()], axis=0)

        for key in rows["13"][mode]:
            ref = (
                "motion"
                if "nll" not in key
                else "adapt_motion_nll" if key.startswith("adapt") else "motion_nll"
            )
            v = average(rows, lambda row: select(row, key))
            diff = v - average(rows, lambda row: select(row, ref))
            ci = np.quantile(diff[indices].mean(1), [0.025, 0.975], axis=0)
            out[mode][key] = dict(
                mean=dict(zip(fields, v.mean(0))),
                reference=ref,
                delta=dict(zip(fields, diff.mean(0))),
                interval=dict(zip(fields, ci.T.tolist())),
            )
    return out


def run(root):
    acquire(root)
    prepared = {k: nd.movie(root, k) for k in (10, 11, 12, *nd.iq.TEST)}
    phase, native = nd.train_native(prepared)
    training = sum(
        [fm.make(root, k, phase, prepared[k], copies=2) for k in (10, 11)], []
    )
    valid = fm.make(root, 12, phase, prepared[12])
    fitted = {}
    models = {}
    for key in SPECS:
        kind = "full" if key == "nll" else key.split("_")[0]
        loss = "nll" if "nll" in key else "brier"
        models[key], fitted[key] = ot.train(training, valid, kind, loss)
    masked = fm.native_mask(prepared[12], phase, 12)
    for key in ("motion_nll", "nll", "hold_nll", "ends_nll"):
        model = ot.transfer(masked, models[key])
        models["adapt_" + key] = model
        fitted["adapt_" + key] = model.weights.tolist()
    rows = {}
    for k in nd.iq.TEST:
        row = {"proxy": ot.proxy(fm.native_mask(prepared[k], phase, k), models)}
        for mode in MODES:
            samples = fm.make(root, k, phase, prepared[k], mode)
            row[mode] = ot.evaluate(samples, models)
        rows[str(k)] = row
    return dict(native=native, rows=rows, fits=fitted)


def example(root, phase, model):
    prepared = nd.movie(root, 13)
    fields, psf = fm.backgrounds(prepared)
    s, y = fm.simulate(
        fields[0], psf, fm.phase_pool(root, 13), 8, 10200000 + 13 * 10000 + 800
    )
    g = fm.graph(s, phase)
    x, edges, _, off = ot.batch([(g, y, 8)])
    P = ot.infer(model, x, edges, off)[0][0]
    rng = np.random.default_rng(42)
    return s, [ot.trajectory_draw(s, P, rng) for _ in range(2)]


def plots(d, demo):
    rows = d["native"]["rows"]
    fig, axes = panels(
        [
            "Native phase forecast",
            "Circular log loss (nats)",
            "What does stability rank?",
        ]
    )
    x = np.arange(13, 21)
    for key, name, col, marker, dx in [
        ("drift", "Extrapolate", rust, "^", -0.19),
        ("hold", "Hold", grey, "s", 0),
        ("full", "Learned", teal, "o", 0.19),
    ]:
        for ax, field in zip(axes[:2], ["cosine", "nll"]):
            val = average(rows, lambda r: r["scores"][key][field])
            ax.scatter(x + dx, val, s=28, label=name, color=col, marker=marker)
            ax.set_xticks(x)
            ax.set_xlabel("Mouse", size=9)
    axes[0].set_ylabel("Mean cosine", size=9)
    for i, (key, col) in enumerate([("step_rank", rust), ("step_hold_rank", grey)]):
        axes[2].scatter(
            x + (i - 0.5) * 0.22,
            average(rows, lambda r: r[key]),
            marker=["^", "s"][i],
            s=30,
            color=col,
        )
    axes[2].set_xticks(x)
    axes[2].set_xlabel("Mouse   ·   upper minus lower quartile", size=9)
    output(fig, axes[0], "native_dynamics")
    s, draws = demo
    fig, axes = panels(
        [
            f"{len(s.start)} observed fragments",
            *[
                f"Draw {j+1}   ·   {len(sample)} paths"
                for j, sample in enumerate(draws)
            ],
        ]
    )
    colors = [
        teal,
        blue,
        rust,
        "#ba8b22",
        "#814496",
        "#768d44",
        "#7f4938",
        "#307d94",
        "#aa5484",
        "#37415e",
        "#d5754d",
    ]
    for j, ax in enumerate(axes):
        if j:
            for l, (start, pos) in enumerate(draws[j - 1]):
                ax.plot(
                    start + np.arange(len(pos)),
                    pos[:, 0],
                    lw=1.3,
                    color=colors[l % len(colors)],
                )
        for start, pos in zip(s.start, s.pos):
            ax.plot(
                start + np.arange(3),
                pos[:, 0],
                color=navy if j == 0 else grey,
                lw=1.5 if not j else 0.6,
                marker="o",
                ms=2.4,
                alpha=1 if not j else 0.65,
            )
        ax.set_xlim(-1, 48)
        ax.set_ylim(-5.5, 5.5)
        ax.set_xlabel("Frame", size=9)
    axes[0].set_ylabel("Axial coordinate (pixels)", size=9)
    fig.text(
        0.5,
        0.04,
        "Mouse 13 background   /   8 injected sources   /   grey dots show the same observations in both samples",
        ha="center",
        size=10,
        color=navy,
    )
    fig.savefig(OUT / "open_transport.png", dpi=180, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    fig, (a, b, c) = panels(
        ["Identity F1 (%)", "Brier change by mouse", "Masked native fragments"]
    )
    scores = d["summary"]
    for name, label, col, marker, dx in [
        ("motion_nll", "Motion", grey, "s", -0.19),
        ("hold_nll", "Hold", blue, "^", 0),
        ("nll", "Learned phase", teal, "o", 0.19),
    ]:
        r = scores["faint"][name]["mean"]
        a.plot(
            [1, 2, 3],
            [100 * r[f"f1_{h}"] for h in [1, 2, 3]],
            lw=1.6,
            marker=marker,
            color=col,
            label=label,
            ms=5,
        )
        delta = average(
            d["rows"],
            lambda z: z["proxy"]["adapt_" + name]["brier"] - z["proxy"][name]["brier"],
        )
        c.scatter(x + dx, delta, s=28, marker=marker, color=col)
    a.set_xticks([1, 2, 3])
    a.set_xlabel("Successive links", size=9)
    for mode, col, marker, dx in [
        ("faint", teal, "o", -0.10),
        ("scramble", rust, "x", 0.1),
    ]:
        v = average(
            d["rows"],
            lambda r: np.mean(
                [
                    r[mode]["nll"][k]["brier"] - r[mode]["motion_nll"][k]["brier"]
                    for k in ("4", "8")
                ]
            ),
        )
        b.scatter(x + dx, v, marker=marker, s=30, color=col)
    for ax, label in [
        (b, "Mouse   ·   learned phase minus motion"),
        (c, "Mouse   ·   after minus before transfer"),
    ]:
        ax.axhline(0, color=navy, ls="--", lw=0.9)
        ax.set_xticks(x)
        ax.set_xlabel(label, size=9)
    b.set_ylim(-0.056, 0.066)
    b.text(
        0.04, 0.035, "×   Scrambled phase", transform=b.transAxes, color=rust, size=9
    )
    output(fig, a, "gap_transfer")


def save(root, d):
    d["summary"] = summarise(d["rows"])
    (OUT / "gap_transfer.json").write_text(
        json.dumps(d, allow_nan=False, default=float, separators=(",", ":")) + "\n"
    )
    phase = {key: np.asarray(v) for key, v in d["native"]["weights"].items()}
    model = ot.Potential("full")
    model.load_state_dict(
        {
            key: ot.torch.tensor(v, dtype=ot.torch.float64)
            for key, v in d["fits"]["nll"]["weights"].items()
        }
    )
    plots(d, example(root, phase, model))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root, run(root))
