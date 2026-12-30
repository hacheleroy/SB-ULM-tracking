"""Local memory, target-only calibration and joint field transport experiments."""

from pathlib import Path
import json, sys
import numpy as np
from . import local_memory as lm, field_transport as ft, decoy_transfer as dt
from .bridge_transfer import panels, output, navy, grey, teal, blue, rust, OUT


def examples(root, code):
    prepared = lm.prepare(root, code, 68)
    return [lm.simulate(prepared, code, k, 0.5, 99100) for k in (2, 3)]


def run_iq(root):
    train = examples(root, 10) + examples(root, 11)
    model = lm.fit(train), lm.simple_fit(train)
    temp = ft.temperatures(examples(root, 12), model)
    rows = {str(code): evaluate_movie(root, code, model, temp) for code in lm.iq.TEST}
    return dict(
        coef=[x.tolist() for x in model],
        native={str(code): lm.native(root, code, model[0]) for code in lm.iq.TEST},
        temperatures=temp,
        rows=rows,
        summary=summary(rows),
    )


def evaluate_movie(root, code, model, temp):
    rows = {}
    data = lm.prepare(root, code, 68)

    for k in (2, 3):
        for level in (25, 75):
            scene, truth = lm.simulate(data, code, k, level / 100, 99200)
            seed = 99500 + code * 10 + k
            result, perm, p, q, prior = ft.infer(scene, model, seed, temp)
            # A second quadrature checks sensitivity to endpoint and path draws.
            repeat = ft.infer(scene, model, seed + 10000, temp, draws=8)[0]
            values = ft.score(result, perm, truth)
            values["repeat"] = ft.score({"repeat": repeat["joint"]}, perm, truth)[
                "repeat"
            ]
            memory = {
                name: lm.evaluate(v, truth["memory"])
                for name, v in [
                    ("fixed", p),
                    ("simple", lm.expit(lm.evidence(scene)[..., :2] @ model[1])),
                    ("adapted", q),
                    ("half", np.full_like(p, 0.5)),
                ]
            }
            rows[f"{k}_{level}"] = dict(priors=prior, identity=values, memory=memory)
    return rows


def animal(rows, group, method, metric, condition=None):
    out = []
    for mouse in range(13, 21):
        x = [
            v[group][method][metric]
            for k, blocks in rows.items()
            if (15 if k == "25" else int(k)) == mouse
            for name, v in blocks.items()
            if condition is None or condition == name
        ]
        out.append(np.mean(x))
    return np.array(out)


def summary(rows):
    rng = np.random.default_rng(99578)
    samples = rng.integers(0, 8, size=(10000, 8))
    out = {}
    for key in [None, *rows["13"]]:
        stats = {}
        for group, baseline in [("memory", "fixed"), ("identity", "motion")]:
            stats[group] = {}
            for method, fields in rows["13"]["2_25"][group].items():
                stats[group][method] = {}
                for field in fields:
                    v = animal(rows, group, method, field, key)
                    delta = v - animal(rows, group, baseline, field, key)
                    stats[group][method][field] = dict(
                        mean=v.mean(),
                        delta=delta.mean(),
                        interval=np.quantile(
                            delta[samples].mean(1), [0.025, 0.975]
                        ).tolist(),
                        lower=int((delta < 0).sum()),
                    )
        out[key or "all"] = stats
    return out


def main(ultra, mouse):
    lm.iq.rb.acquire(mouse)
    if not (mouse / "iq12.npy").exists():
        from . import mouse_iq

        mouse_iq.SIZES[12] = 178547026909
        try:
            np.save(mouse / "iq12.npy", mouse_iq.read(12, mouse))
        finally:
            del mouse_iq.SIZES[12]
    data = dict(
        iq=run_iq(mouse),
        long=dt.run(
            ultra, json.loads((OUT / "bridge_transfer.json").read_text())["long"]
        ),
    )
    save(data)


def contrasts(data):
    rows = data["rows"]
    rng = np.random.default_rng(9991)
    samples = rng.integers(0, 8, (10000, 8))
    out = {}
    for name, ref in [
        ("local", "constant"),
        ("local", "simple"),
        ("shift", "local"),
        ("joint", "shift"),
        ("joint", "rotated"),
    ]:
        d = animal(rows, "identity", name, "brier") - animal(
            rows, "identity", ref, "brier"
        )
        out[name + "_vs_" + ref] = dict(
            delta=d.mean(),
            lower=int((d < 0).sum()),
            interval=np.quantile(d[samples].mean(1), [0.025, 0.975]).tolist(),
        )
    return out


def figures(data):
    iq = data["iq"]
    d = iq["summary"]
    names = ["2_25", "3_25", "2_75", "3_75"]
    fig, (a, b, c) = panels(
        [
            "Persistence Brier score ↓",
            "Native phase forecast",
            "Native ranking by mouse",
        ]
    )
    x = np.arange(4)
    for shift, key, label, col in [
        (-0.25, "simple", "Phase step", grey),
        (0, "fixed", "Learned", blue),
        (0.25, "adapted", "Prior shift", teal),
    ]:
        a.bar(
            x + shift,
            [d[z]["memory"][key]["brier"]["mean"] for z in names],
            0.24,
            color=col,
            label=label,
        )
    a.set_xticks(x, ["2 / 25%", "3 / 25%", "2 / 75%", "3 / 75%"])
    a.set_xlabel("Sources / persistence rate", size=9)
    a.set_ylim(0, 0.26)

    def native(key, metric):
        return np.array(
            [
                np.mean(
                    [
                        v["scores"][key][metric]
                        for k, v in iq["native"].items()
                        if (15 if k == "25" else int(k)) == mouse
                    ]
                )
                for mouse in range(13, 21)
            ]
        )

    for i, (key, col) in enumerate(
        [
            ("learned", blue),
            ("slow_phase", grey),
            ("coherence", rust),
            ("magnitude", navy),
        ]
    ):
        lo = native(key, "low").mean()
        hi = native(key, "high").mean()
        b.plot([i, i], [lo, hi], color=col, lw=2)
        b.scatter(
            [i, i], [lo, hi], facecolors=["white", col], edgecolors=col, s=38, zorder=3
        )
    b.set_xticks(x, ["Learned", "Phase step", "Coherence", "Amplitude"], rotation=15)
    b.set_ylabel("Mean cosine", size=9)
    b.set_xlim(-0.5, 3.5)
    for h, key, col, mark in [
        (-0.1, "learned", blue, "o"),
        (0.1, "slow_phase", grey, "^"),
    ]:
        c.scatter(
            np.arange(13, 21) + h, native(key, "difference"), color=col, marker=mark
        )
    c.axhline(0, color=navy, lw=1)
    c.set_xticks(range(13, 21))
    c.set_xlabel("Mouse   ·   upper minus lower quartile", size=9)
    fig.subplots_adjust(wspace=0.36)
    output(fig, a, "local_memory")
    fig, axes = panels(
        ["Choice Brier score ↓", "Expected / true links", "Identity F1 at lag 32 (%)"]
    )
    for ax, field in zip(axes, ["brier", "ratio", "f1"]):
        for i, (name, label, col) in enumerate(
            [
                ("frozen", "Frozen", grey),
                ("adapted", "Estimated null", teal),
                ("conservative", "Full null", rust),
                ("blend", "Half correction", blue),
            ]
        ):
            y = []
            for k in ("1", "2"):
                r = data["long"][k]["summary"][name]
                z = r["choice"]
                y.append(
                    dict(
                        brier=z["brier"],
                        ratio=z["expected"] / z["positive"],
                        f1=100 * r["identity"]["32"]["all_f1"],
                    )[field]
                )
            ax.bar(np.arange(2) + 0.18 * (i - 1.5), y, 0.17, label=label, color=col)
        ax.set_xticks([0, 1], ["2.84 MHz", "7.24 MHz"])
    axes[1].axhline(1, color=navy, lw=1, ls="--")
    output(fig, axes[0], "decoy_transfer")
    fig, axes = panels(
        ["Position RMSE (pixels)", "Identity Brier change", "Joint log loss change"]
    )
    keys = ["constant", "simple", "local", "shift", "joint", "rotated", "repeat"]
    for j, (ax, field) in enumerate(zip(axes, ["mse", "brier", "nll"])):
        ax.grid(False)
        ax.grid(axis="x", color="#e2e7ee")
        for i, key in enumerate(keys):
            s = d["all"]["identity"][key][field]
            col = teal if i in (2, 3) else rust if i in (4, 6) else grey
            if j == 0:
                ax.scatter(np.sqrt(s["mean"]), i, s=38, color=col)
            else:
                ax.plot(np.array(s["interval"]) * 1000, [i, i], color=col, lw=1.7)
                ax.scatter(1000 * s["delta"], i, s=32, color=col)
        ax.set_yticks(
            range(len(keys)),
            (
                [
                    "Constant",
                    "Phase step",
                    "Local memory",
                    "Prior shift",
                    "Joint",
                    "Phase rotation",
                    "Joint redraw",
                ]
                if not j
                else []
            ),
        )
        ax.set_ylim(6.6, -0.6)
        ax.axvline(
            np.sqrt(d["all"]["identity"]["motion"]["mse"]["mean"]) if not j else 0,
            color=navy,
            ls="--",
            lw=1.2,
            label="Motion reference",
        )
        ax.set_xlabel(
            ["Posterior mean", "ΔBrier × 1,000", "Δnats × 1,000"][j], size=9.5
        )
    fig.subplots_adjust(left=0.122, wspace=0.24)
    output(fig, axes[0], "field_transport")


def save(data):
    data["iq"]["contrasts"] = contrasts(data["iq"])
    (OUT / "memory_transfer.json").write_text(
        json.dumps(data, indent=2, default=float, allow_nan=False) + "\n"
    )
    figures(data)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
