"""Learn thresholds by cross-validation on masked acoustic frames."""

import numpy as np
import json, sys
from pathlib import Path
from scipy.ndimage import gaussian_filter
from . import joint_gap as jg
from . import mixture_gap as mix
from .joint_gap import ub, OUT


def train(dev, gt):
    core = jg.fit(dev, gt, True)
    joint = jg.fit(dev, gt, False)
    fits = {}
    for key, w in [("core", core), ("joint", joint)]:
        fits[key] = (w, jg.tune(dev, gt, [g.x @ w for g in dev], key == "core"))
    nets = {}
    for key, k in [("single", 1), ("mixture", 3)]:
        nets[key] = mix.train(dev, gt, k)
        fits[key] = mix.train_link(dev, gt, nets[key])
    return nets, fits


def infer(g, models):
    nets, fits = models
    laws = {key: mix.predict(net, g) for key, net in nets.items()}
    scores = {
        key: ((mix.augment(g, laws[key]) if key in nets else g.x) @ w) - h
        for key, (w, h) in fits.items()
    }
    return laws, scores


def choose(g, score, h=0, extra=0):
    # One-to-one maximum score configuration with a null option per proposal.
    return jg.active(g, score - extra * (~jg.original(g)), h)


def emit(g, scores):
    return {key: jg.active(g, v, 0, key == "core") for key, v in scores.items()}


def render(g, law, idx):
    # Splat all conditional route means, then convolve with a common PSF proxy.
    # This is a magnitude predictor, not coherent RF synthesis.
    p, m, _ = law
    x = g.line[idx, None, 1] + m[idx, :, 1]
    uv = (x * g.r - g.grid[0]) / g.grid[1]
    z = np.floor(uv).astype(int)
    frac = uv - z
    a = 0.5 * (g.a[g.i[idx], 3] + g.b[g.j[idx], 3])
    img = np.zeros((512, 512), "f")
    for i in (0, 1):
        for j in (0, 1):
            u0 = z[..., 0] + i
            v = z[..., 1] + j
            valid = (v >= 0) & (v < 512) & (u0 >= 0) & (u0 < 512)
            weight = (
                a[:, None] * np.exp(p[idx]) * np.prod(1 - abs(frac - [i, j]), axis=-1)
            )
            np.add.at(img, (v[valid], u0[valid]), weight[valid])
    return (
        gaussian_filter(img, 0.85 * g.r / g.grid[1][::-1])[::2, ::2].astype(float) * 10
    )


def context(g, target):
    # Even grid samples. The masked frame enters only as a regression target.
    return np.column_stack(
        [
            np.ones(256**2),
            g.field[:, ::2, ::2].mean(0).ravel(),
            target[::2, ::2].ravel(),
        ]
    )


def gram(base, z):
    x = np.column_stack([base, z.ravel()])
    return x.T @ x / len(x)


def solve(A, temporal=False):
    ix = [0, 1] if temporal else [0, 1, 3]
    w = np.zeros(4)
    w[2] = -1
    w[ix] = np.linalg.solve(A[np.ix_(ix, ix)] + np.eye(len(ix)) * 1e-8, A[ix, 2])
    if w[3] < 0:
        return solve(A, True)
    return w


GRID = [(h, d) for h in (-2, -1, 0, 1, 2) for d in (0, 2, 5, 12)]


def select(prefix, grid=GRID):
    # Four contiguous validation folds. Drop adjacent intervals from training.
    A = np.stack(prefix)
    risk = []
    for fold in np.split(np.arange(len(A)), 4):
        train = (np.arange(len(A)) < fold.min() - 1) | (
            np.arange(len(A)) > fold.max() + 1
        )
        coef = np.stack([solve(x) for x in A[train].mean(0)])
        risk.append(np.einsum("bi,bij,bj->b", coef, A[fold].mean(0), coef))
    risk = np.mean(risk, 0)
    best = int(np.argmin(risk))
    fixed = grid.index((0, 0))
    gains = {
        name: solve(A[:, j].mean(0))
        for name, j in [("mixture", fixed), ("masked", best)]
    }
    gains["temporal"] = solve(A[:, fixed].mean(0), True)
    return grid[best], gains, risk


def margins(g, law, scores, target, grid=GRID, core=False):
    base = context(g, target)
    return [
        gram(
            base,
            render(
                g,
                law,
                jg.active(g, scores, h, True) if core else choose(g, scores, h, d),
            ),
        )
        for h, d in grid
    ]


WIDE = [(h, d) for h in range(-4, 4) for d in (0, 2, 5, 12)]
GRIDS = {"core": [(h, 0) for h in range(-4, 4)], "single": WIDE, "mixture": WIDE}


def compare(blocks):
    # 11 groups of nine adjacent intervals each.
    w = np.random.default_rng(9517).multinomial(11, np.full(11, 1 / 11), size=5000)

    def f1(key):
        c = w @ np.array(blocks[key]).reshape(11, 9, -1).sum(1)
        return 2 * c[:, 0] / (c[:, 1] + c[:, 2])

    pairs = [
        ("joint", "core"),
        ("single", "joint"),
        ("mixture", "single"),
        ("masked", "mixture"),
        ("masked", "core"),
    ]
    pairs += [
        ("wide_mixture", "wide_single"),
        ("wide_mixture", "wide_core"),
        ("wide_mixture", "mixture"),
        ("wide_mixture", "wide_no_extra"),
        ("wide_mixture", "weak_only"),
        ("weak_only", "wide_no_extra"),
        ("wide_single", "wide_core"),
    ]
    return {
        a + "_" + b: np.quantile(f1(a) - f1(b), [0.025, 0.975]).tolist()
        for a, b in pairs
    }


def report(stats):
    out = {}
    for key, values in stats.items():
        d = np.concatenate(values)
        out[key] = dict(
            n=len(d),
            nll=d[:, 0].mean(),
            rmse_um=np.sqrt(d[:, 1].mean()),
            separated=d[:, 2].mean(),
            coverage=[float((d[:, 3] <= q / 10).mean()) for q in range(1, 10)],
        )
    return out


def experiment(test, models, make=jg.make):
    raw, _, grid, cfg, _, _, starts = test
    prefix = {key: [] for key in GRIDS}
    wide = {}
    wide_mse = {key: [] for key in GRIDS}
    pred = []
    mse = []
    for k, t in enumerate(starts):
        if k == 24:
            continue
        g = make(test, t)
        laws, scores = infer(g, models)
        laws["core"] = (np.zeros((len(g.i), 1)), g.prior[:, None], None)
        if k < 24:
            target = ub.field(raw[t + 2], grid, g.r, cfg["scale"])
            for method, opts in GRIDS.items():
                prefix[method].append(
                    margins(
                        g, laws[method], scores[method], target, opts, method == "core"
                    )
                )
            if k == 23:
                selected, gains, risk = select(
                    np.array(prefix["mixture"])[:, [WIDE.index(x) for x in GRID]]
                )
                for method, opts in GRIDS.items():
                    pair, coef, cv = select(prefix[method], opts)
                    wide[method] = dict(
                        offsets=pair, coef=coef["masked"].tolist(), cv=cv.tolist()
                    )
            continue
        ids = emit(g, scores)
        ids["masked"] = choose(g, scores["mixture"], *selected)
        # Predictions are frozen before the target frame is used.
        target = ub.field(raw[t + 2], grid, g.r, cfg["scale"])
        base = context(g, target)
        for method, selection in wide.items():
            h, d = selection["offsets"]
            idx = (
                jg.active(g, scores[method], h, True)
                if method == "core"
                else choose(g, scores[method], h, d)
            )
            ids["wide_" + method] = idx
        h, d = wide["mixture"]["offsets"]
        ids["wide_no_extra"] = jg.active(g, scores["mixture"], h, True)
        # Fixed decisions apart from removing extrapolated proposals.
        project = (g.a[g.i, 4] == 2) | (g.b[g.j, 4] == 2)
        ids["weak_only"] = choose(
            g, np.where(project, -np.inf, scores["mixture"]), h, d
        )
        # Predictions are frozen before the target frame is used.
        target = ub.field(raw[t + 2], grid, g.r, cfg["scale"])
        base = context(g, target)
        losses = []
        for method, selection in wide.items():
            w = np.array(selection["coef"])
            wide_mse[method].append(
                w @ gram(base, render(g, laws[method], ids["wide_" + method])) @ w
            )
        for key in ["mixture", "masked", "temporal"]:
            z = (
                render(g, laws["mixture"], ids[key])
                if key != "temporal"
                else np.zeros(256**2)
            )
            losses.append(gains[key] @ gram(base, z) @ gains[key])
        mse.append(losses)
        pred.append(ids)
    # The entire test prediction pass is complete. Read independent tracks now.
    counts = {key: [] for key in pred[0]}
    stats = {
        key: []
        for key in ("linear", "single", "mixture", "anchored", "anchored_single")
    }
    crowded = {key: [] for key in stats}
    near = {key: [] for key in stats}
    for t, ids, gt in zip(starts[25:], pred, jg.references(test)[25:]):
        g = make(test, t)
        for key, idx in ids.items():
            counts[key].append(jg.counts(g, idx, gt))
        ix, y, close, contact = mix.marked(g, gt)
        for key in stats:
            if key == "anchored":
                law = mix.anchored(mix.predict(models[0]["mixture"], g, ix))
            elif key == "anchored_single":
                law = mix.anchored(mix.predict(models[0]["single"], g, ix))
            elif key == "linear":
                law = (
                    np.zeros((len(y), 1)),
                    np.zeros((len(y), 1, 3, 2)),
                    np.full((len(y), 1), 0.48),
                )
            else:
                law = mix.predict(models[0][key], g, ix)
            diag = mix.diagnostic(law, y, g.r)
            stats[key].append(diag)
            crowded[key].append(diag[close])
            near[key].append(diag[contact])
    loss = np.array(mse)
    dif = loss.reshape(11, 9, 3).mean(1)
    w = np.random.default_rng(9521).multinomial(11, np.full(11, 1 / 11), size=5000) / 11
    paired = w @ (dif[:, 1] - dif[:, 0])
    for method in wide:
        wide[method]["mse"] = np.mean(wide_mse[method])
    return dict(
        wide=wide,
        contact=report(near),
        demo_cuts={k: h for k, (_, h) in models[1].items()},
        offsets=selected,
        coefficients={k: v.tolist() for k, v in gains.items()},
        cv_grid=[[*pair, v] for pair, v in zip(GRID, risk)],
        image_mse=dict(zip(["mixture", "masked", "temporal"], loss.mean(0))),
        mse_delta95=np.quantile(paired, [0.025, 0.975]).tolist(),
        paths=report(stats),
        crowded=report(crowded),
        metrics={k: jg.metrics(sum(v)) for k, v in counts.items()},
        delta95=compare(counts),
        interval_counts={k: np.array(v).tolist() for k, v in counts.items()},
    )


def run(root, k):
    dev, test = jg.sequences(root, k)
    models = train([jg.make(dev, t) for t in dev[6]], jg.references(dev))
    return experiment(test, models)


def figures(data):
    import matplotlib.pyplot as plt

    navy, grey, teal, rust, blue = "#1f3653", "#6b7c90", "#00796e", "#bc4a22", "#3158a0"
    movies = [data["1"], data["2"]]
    freqs = ["2.84 MHz", "7.24 MHz"]

    def panels(titles):
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.68))
        for i, (ax, name) in enumerate(zip(axs, titles)):
            ax.set_title(
                "ABC"[i] + "   " + name,
                loc="left",
                fontsize=12,
                color=navy,
                fontweight="bold",
                pad=12,
            )
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#b6c4d2")
            ax.grid(axis="y", color="#e4e8ef")
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=6, labelsize=9, color=navy, labelcolor=navy)
        fig.subplots_adjust(left=0.055, right=0.982, top=0.85, bottom=0.23, wspace=0.26)
        return fig, axs

    def save(fig, ax, name):
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=10)
        fig.savefig(OUT / (name + ".png"), dpi=180, facecolor="white")
        plt.close(fig)

    fig, (a, b, c) = panels(
        [
            "Link F1 at 2.84 MHz (%)",
            "Link F1 at 7.24 MHz (%)",
            "Added links after tuning",
        ]
    )
    for ax, movie in zip((a, b), movies):
        v = movie["metrics"]
        for i, key in enumerate(["core", "single", "mixture"]):
            y = [v[k]["f1"] * 100 for k in [key, "wide_" + key]]
            ax.plot([i, i], y, color="#b5c3ce", lw=2)
            for j, (color, shape, text) in enumerate(
                [(grey, "s", "Fixed threshold"), (teal, "o", "Masked-frame tuning")]
            ):
                ax.scatter(
                    i,
                    y[j],
                    s=45,
                    color=color,
                    marker=shape,
                    zorder=3,
                    label=text if i == 0 else None,
                )
                ax.annotate(
                    f"{y[j]:.2f}",
                    (i, y[j]),
                    ha="center",
                    xytext=(0, 8 if j else -16),
                    textcoords="offset points",
                    fontsize=9,
                    color=color,
                )
        ax.set(
            ylim=(28.5, 39.25),
            xlim=(-0.45, 2.45),
            xticks=range(3),
            xticklabels=["Original peaks", "Gaussian", "Mixture"],
        )
    v = movies[0]["metrics"]["wide_mixture"]
    total = [v["extra"] - v["extrapolated"], v["extrapolated"]]
    good = [v["extra_correct"] - v["extrapolated_correct"], v["extrapolated_correct"]]
    x = np.arange(2)
    c.bar(x, total, color="#d7dfe8", width=0.57)
    c.bar(x, good, color=teal, width=0.57)
    for i in x:
        c.text(
            i,
            total[i] + 40,
            f"{good[i]} / {total[i]}",
            ha="center",
            fontsize=10,
            color=navy,
        )
    c.set(xticks=x, xticklabels=["Weak peaks", "Extrapolation"], ylim=(0, 2020))
    c.text(
        0.98,
        0.92,
        "2.84 MHz",
        transform=c.transAxes,
        ha="right",
        fontsize=10,
        color=navy,
    )
    c.text(
        0.98,
        0.76,
        "7.24 MHz\nNo extra links",
        transform=c.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=grey,
    )
    save(fig, a, "masked_gap")
    fig, (a, b, c) = panels(
        [
            "Midpoint coverage · 2.84 MHz",
            "Midpoint coverage · 7.24 MHz",
            "Path log loss (nats)",
        ]
    )
    q = np.arange(10, 100, 10)
    for ax, movie in zip([a, b], movies):
        ax.plot([0, 100], [0, 100], ls=":", color="#8495a8", lw=1.4)
        for name, label, color, style in [
            ("linear", "Brownian", grey, "--"),
            ("single", "Gaussian", blue, "-"),
            ("mixture", "Mixture", rust, "-"),
            ("anchored", "Mixture + Brownian", teal, "-"),
        ]:
            ax.plot(
                q,
                100 * np.array(movie["paths"][name]["coverage"]),
                style,
                color=color,
                lw=2,
                label=label,
                marker="o",
                ms=3,
            )
        ax.set(
            xlim=(0, 100),
            ylim=(0, 100),
            xticks=np.arange(0, 101, 20),
            xlabel="Nominal coverage (%)",
        )
        ax.xaxis.label.set_size(9)
    a.set_ylabel("Observed coverage (%)", fontsize=9)
    for i, (name, col) in enumerate(
        [("linear", grey), ("single", blue), ("mixture", rust), ("anchored", teal)]
    ):
        x = np.arange(2) + 0.21 * (i - 1.5)
        y = [v["paths"][name]["nll"] for v in movies]
        c.bar(x, y, width=0.18, color=col)
        for u0, v in zip(x, y):
            c.text(u0, v + 0.6, f"{v:.1f}", ha="center", fontsize=8.5, color=navy)
    c.set(xticks=[0, 1], xticklabels=freqs, ylim=(0, 34))
    save(fig, a, "mixture_gap")


def save(data):
    (OUT / "masked_gap.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    figures(data)


if __name__ == "__main__":
    save({str(k): run(Path(sys.argv[1]), k) for k in (1, 2)})
