"""Conditional Gaussian Schrödinger bridges and unlabelled operating points."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates
import torch

from . import residual_bridge as rb
from .residual_bridge import jb, ap, cf, hb, mb, sg, H, N, L, TEST, OUT

SIGMA = 0.48
END_SD = 0.15
DRAWS = 16


def coupling(d, sigma, sd):
    """Cross covariance per coordinate for equal isotropic endpoint variances."""
    var = sd**2
    q = sigma**2 * d
    return 2 * var**2 / (np.sqrt(q * q + 4 * var**2) + q)


def green(s, t, d):
    return np.minimum(s, t) - s * t / d


def moments(f, times, sigma, sd):
    """Arbitrary query times for one tilted bridge. f has d-1 rows."""
    times = np.asarray(times, float)
    d = len(f) + 1
    if np.any((times < 0) | (times > d)) or sigma <= 0 or sd <= 0:
        raise ValueError("Invalid time or variance")
    u = times / d
    delta = sigma**2 * green(times[:, None], np.arange(1, d), d) @ f
    basis = np.stack([1 - u, u], 1)
    c = coupling(d, sigma, sd)
    C = basis @ np.array([[sd**2, c], [c, sd**2]]) @ basis.T
    return delta, C + sigma**2 * green(times[:, None], times, d)


def draw(start, end, f, times, sigma, sd, rng, n=1):
    """Generate continuous-space trajectories at any requested time grid."""
    delta, C = moments(f, times, sigma, sd)
    mean = start + (end - start) * np.asarray(times)[:, None] / (len(f) + 1) + delta
    return mean + np.linalg.cholesky(C) @ rng.normal(size=(n, len(times), 2))


def probe(z, pos):
    ix = np.arange(len(pos)).reshape((-1,) + (1,) * (pos.ndim - 2)) * H + np.arange(H)
    return map_coordinates(
        z.reshape(-1, L, L),
        [np.broadcast_to(ix, pos.shape[:-1]), 12 + pos[..., 0], 12 + pos[..., 1]],
        order=1,
    )


def geometry(obs):
    x, v, t, r = obs[:4]
    d = np.column_stack([t, np.full(len(t), H + 1)])
    slope = np.concatenate(
        [(r[:, None] - x[:, :, None]) / t[:, None, :, None], v[:, :, None]], axis=2
    )
    loc = x[:, :, None, None] + slope[:, :, :, None] * np.arange(1, H + 1)[:, None]
    return loc, d


def descriptors(obs, res):
    line, d = geometry(obs)
    z = obs[-1]
    ref = obs[4][:, :, -1].conj()[:, :, None, None]
    centered = z - z.mean(1, keepdims=True)

    def read(p):
        a = probe(res, p) * ref
        b = probe(centered, p) * ref
        return np.stack(
            [
                np.log1p(abs(a)),
                np.log1p(abs(b)),
                a.real / (1 + abs(a)),
                a.imag / (1 + abs(a)),
                b.real / (1 + abs(b)),
            ],
            -1,
        )

    features = []
    for step in np.eye(2):
        features.append(
            np.concatenate(
                [read(line + step * h) - read(line - step * h) for h in (0.5, 1.25)], -1
            )
        )
    f = np.stack(features, -2)
    return f * (np.arange(1, H + 1) < d[:, None, :, None])[..., None, None]


def design(f, d, sigma=SIGMA):
    s = np.arange(1, H + 1)
    duration = d[..., None, None]
    G = green(s[:, None], s, duration)
    G *= (s[:, None] < duration) & (s < duration)
    return sigma**2 * np.einsum("bjst,bijtkl->bijskl", G, f, optimize=True)


def ridge(X, y, penalty=0.01):
    x = X.reshape(-1, X.shape[-1])
    return np.linalg.solve(
        x.T @ x + len(x) * penalty * np.eye(x.shape[1]), x.T @ y.ravel()
    )


def force_data(root, cfg):
    _, model, test, adapted = rb.prepare(root, 10, cfg)
    xx, yy = [], []
    for seed in range(94010, 94014):
        obs, truth = sg.simulate(test, seed, 256)
        for i in range(0, 256, 32):
            sl = slice(i, i + 32)
            q = mb.subset(obs, sl)
            y, dur, _, pos = mb.subset(truth, sl)
            res, _ = rb.residual(model, adapted["psf"], q[-1], q[2], q[3])
            line, d = geometry(q)
            X = design(descriptors(q, res), d)
            a, b, h = np.where(
                (y[..., None] < N) & (np.arange(1, H + 1) < dur[..., None])
            )
            j = y[a, b]
            xx.append(X[a, b, j, h])
            yy.append(pos[a, b, h] - line[a, b, j, h])
    return np.concatenate(xx), np.concatenate(yy)


def fit_force(root, cfg):
    return ridge(*force_data(root, cfg))


def force_ablation(root, cfg):
    # Refit each guidance model on the identical set of training coordinates.
    x, y = force_data(root, cfg)
    choices = {
        "centered": [1, 4, 6, 9],
        "magnitude": [0, 1, 5, 6],
        "residual": [0, 2, 3, 5, 7, 8],
        "full": list(range(10)),
    }
    w = np.zeros((10, len(choices)))
    for i, ix in enumerate(choices.values()):
        w[ix, i] = ridge(x[..., ix], y)
    rows = {}
    for code in TEST:
        _, model, test, adapted = rb.prepare(root, code, cfg)
        obs, truth = sg.simulate(test, 91000 + code, 256)
        err = []
        for i in range(0, 256, 32):
            sl = slice(i, i + 32)
            q = mb.subset(obs, sl)
            res, _ = rb.residual(model, adapted["psf"], q[-1], q[2], q[3])
            line, d = geometry(q)
            pred = design(descriptors(q, res), d) @ w
            y, dur, _, pos = mb.subset(truth, sl)
            a, b, h = np.where(
                (y[..., None] < N) & (np.arange(1, H + 1) < dur[..., None])
            )
            j = y[a, b]
            delta = pos[a, b, h] - line[a, b, j, h]
            err.append(((delta[..., None] - pred[a, b, j, h]) ** 2).sum(1))
        rows[str(code)] = dict(zip(choices, np.sqrt(np.concatenate(err).mean(0))))
    return dict(
        movie=rows, mean={k: np.mean([a[k] for a in rows.values()]) for k in choices}
    )


def sample_returns(logits, obs, res, params, rng, steps=8):
    """Sample exclusive identities, then fresh paths on a sub-frame grid for returns."""
    assigned = ap.sample(logits, rng)
    f = descriptors(obs, res) @ params
    paths = {}
    x, _, t, r = obs[:4]
    for a, b in zip(*np.where(assigned < N)):
        j = assigned[a, b]
        d = t[a, j]
        grid = np.linspace(0, d, steps * d + 1)
        paths[a, b] = draw(
            x[a, b], r[a, j], f[a, b, j, : d - 1], grid, SIGMA, END_SD, rng
        )[0]
    return assigned, paths


def paths(line, d, shift, rng, k):
    # Disintegrate into endpoint coupling and pinned Brownian paths.
    # Censored edges use an unconditioned walk and the original velocity.
    if k % 2:
        raise ValueError("Even antithetic budget required")
    b, n, m = line.shape[:3]
    eps = rng.normal(size=(b, n, m, k // 2, H + 2, 2))
    eps = np.concatenate([eps, -eps], 3)
    walk = SIGMA * eps[..., 2:, :].cumsum(-2)
    t = d[:, None, :, None, None, None]
    last = np.take_along_axis(walk, (t - 1).clip(max=H - 1), axis=-2)
    u = np.arange(1, H + 1)[:, None] / t
    corr = coupling(t, SIGMA, END_SD) / END_SD**2
    a = END_SD * eps[..., 0:1, :]
    z = corr * a + END_SD * np.sqrt(1 - corr**2) * eps[..., 1:2, :]
    pinned = walk - u * last + (1 - u) * a + u * z + shift[..., None, :, :]
    return line[..., None, :, :] + np.where(t <= H, pinned, walk)


def features(obs, loc, d, res):
    z = obs[-1]
    ref = obs[4][:, :, -1].conj()[:, :, None, None, None]
    v = probe(z - z.mean(1, keepdims=True), loc) * ref
    w = probe(res, loc) * ref
    lag = d[:, None, :, None, None]
    time = np.arange(1, H + 1)
    end = np.broadcast_to(time == lag, v.shape)
    u = v / (1 + abs(v))
    h = w / (1 + abs(w))
    a = (
        np.stack([np.log1p(abs(v)), u.real, abs(u.imag), end], -1)
        * (time <= lag)[..., None]
    )
    b = np.stack([np.log1p(abs(w)), h.real, h.imag], -1) * (time < lag)[..., None]
    return torch.as_tensor(np.concatenate([a, b], -1), dtype=torch.float32)


@torch.no_grad()
def score(obs, feat, d, cfg, net):
    # Use the same continuous expectation in the frozen local and residual heads.
    # The path score is integrated into the edge potential, not used to resample
    # a finite set of paths after drawing the assignment.
    history = ap.history(obs[4])
    f = cfg["model"]
    law = f.law(hb.lc.tensor(history), feat[..., :4], torch.as_tensor(d))
    edge, _ = hb.lc.integrate(*law)
    geom = ap.geometry(*obs[:4])
    inv = json.loads((OUT / "latent_coherence.json").read_text())[
        "inverse_temperatures"
    ]["joint"]
    original = (geom + torch.nn.functional.pad(edge, (0, 1)).numpy()) * inv
    weights = sg.frozen()["params"]
    private = np.arange(N + 2) == N
    link = np.arange(N + 2) < N
    base = (
        geom * weights[0]
        + (original - geom) * weights[1]
        + link * weights[2]
        + private * weights[3]
    )
    extra = np.stack(
        np.broadcast_arrays(base[:, :, :-1].clip(-10, 5) / 4, d[:, None, :] / H), -1
    )
    aux = np.concatenate(
        [extra, np.broadcast_to(history[:, :, None], (*extra.shape[:3], 5))], -1
    )
    a = hb.lc.tensor(aux)[:, :, :, None].expand(-1, -1, -1, feat.shape[3], -1)
    h = net.enc(torch.cat([feat.flatten(-2), a], -1))
    z = 4 * torch.tanh(net.logit(h).squeeze(-1) / 4)
    incr = z.logsumexp(-1) - np.log(z.shape[-1])
    return base + torch.nn.functional.pad(incr, (0, 1)).numpy()


def path_stats(line, d, shift, truth):
    y, dur, _, pos = truth
    a, b, h = np.where((y[..., None] < N) & (np.arange(1, H + 1) < dur[..., None]))
    j = y[a, b]
    tau = d[a, j]
    u = (h + 1) / tau
    var = (
        SIGMA**2 * (h + 1) * (1 - u)
        + END_SD**2 * ((1 - u) ** 2 + u**2)
        + 2 * u * (1 - u) * coupling(tau, SIGMA, END_SD)
    )
    error = ((pos[a, b, h] - line[a, b, j, h] - shift[a, b, j, h]) ** 2).sum(-1)
    return np.stack(
        [
            error,
            error / var <= -2 * np.log(0.1),
            np.log(2 * np.pi * var) + 0.5 * error / var,
        ],
        1,
    )


def continuous(root, code, cfg, net, params, k=DRAWS, split=None):
    _, model, test, adapted = rb.prepare(root, code, cfg)
    if split is not None:
        test = hb.donors(test["iq"][24 * split : 24 * (1 + split)])
        obs, truth = sg.simulate(test, 94800 + code + split * 100, 256)
    else:
        obs, truth = sg.simulate(test, (103000 if code == 11 else 91000) + code, 256)
    out = {}
    for name, coef in [("brownian", 0.0), ("continuous", 1.0)]:
        if split is not None and name == "brownian":
            continue
        g = np.random.default_rng(
            94400 + code + (0 if split is None else 500 * (split + 1))
        )
        logits = []
        stats = []
        for i in range(0, 256, 16):
            sl = slice(i, i + 16)
            q = mb.subset(obs, sl)
            res, _ = rb.residual(model, adapted["psf"], q[-1], q[2], q[3])
            line, d = geometry(q)
            m = (
                design(descriptors(q, res), d) @ params * coef
                if coef
                else np.zeros_like(line)
            )
            loc = paths(line, d, m, g, k)
            logits.append(score(q, features(q, loc, d, res), d, adapted, net))
            if split is None:
                stats.append(path_stats(line, d, m, mb.subset(truth, sl)))
        out[name] = ap.marginal(np.concatenate(logits))
        if split is None:
            out[name + "_path"] = np.concatenate(stats)
    if split != 0:
        out["y"] = truth[0]
    return out


def risk(p, penalty):
    # Expected false link among sources with no return under the fitted model.
    gain = p.copy()
    gain[:, :, :N] -= penalty
    link = ap.decide(gain) < N
    negative = p[:, :, N:].sum(-1)
    return float((negative * link).sum() / negative.sum())


def adapt(p, target=0.1):
    # Learn one scalar penalty by minimizing squared posterior risk discrepancy.
    grid = np.arange(-10, 81) / 100
    rates = np.array([risk(p, x) for x in grid])
    return float(grid[np.argmin(abs(rates - target))])


def transfer(early, late, fixed):
    p = early["continuous"]
    q = late["continuous"]
    y = late["y"]
    out = {}
    for key, a in [("frozen", fixed), ("adaptive", adapt(p))]:
        out[key] = dict(penalty=a, predicted=risk(p, a), **rb.point(q, y, a))
    return out


def split_test(root, code, cfg, net, params, fixed):
    early = continuous(root, code, cfg, net, params, split=0)
    late = continuous(root, code, cfg, net, params, split=1)
    return transfer(early, late, fixed)


def metrics(a, five=None):
    out = {}
    y = a["y"]
    p = {key: a[key] for key in ("brownian", "continuous")}
    if five is not None:
        p["five"] = five
    for key, z in p.items():
        np.testing.assert_allclose(z.sum(-1), 1, atol=1.0e-7)
        assert z[:, :, :N].sum(1).max() <= 1 + 1.0e-7
        row = dict(
            brier=cf.marginal_metrics(z, y)[0]["brier"],
            at10=hb.matched(z, y, np.ones((1, len(y))), True)[0, 1],
        )
        if key != "five":
            e = a[key + "_path"]
            row.update(
                n=len(e),
                rmse=np.sqrt(e[:, 0].mean()),
                coverage90=e[:, 1].mean(),
                nll=e[:, 2].mean(),
            )
        out[key] = row
    return out


def other(code):
    return [j for j in TEST if (15 if code == 25 else code) != (15 if j == 25 else j)]


def calibration(blocks, fixed):
    # Fit the pooled control solely on other animals' early blocks.
    grid = np.arange(-10, 81) / 100
    rates = {
        i: np.array([risk(block["early"], v) for v in grid])
        for i, block in blocks.items()
    }
    mass = {i: block["early"][:, :, N:].sum() for i, block in blocks.items()}
    rows = {}
    for code, b in blocks.items():
        others = other(code)
        curve = np.average(
            [rates[i] for i in others], axis=0, weights=[mass[i] for i in others]
        )
        pooled = grid[np.argmin(abs(curve - 0.1))]
        e = b["early"]
        row = transfer(dict(continuous=e), dict(continuous=b["late"], y=b["y"]), fixed)
        row["pooled"] = dict(
            penalty=pooled,
            predicted=risk(e, pooled),
            **rb.point(b["late"], b["y"], pooled),
        )
        rows[str(code)] = row
    return rows


def average(rows):
    return {
        key: {m: np.mean([v[key][m] for v in rows.values()]) for m in val if m != "n"}
        for key, val in next(iter(rows.values())).items()
    }


def summary(params, rows, mc, blocks, fixed):
    cal = calibration(blocks, fixed)
    means = average(cal)
    for key in means:
        means[key]["mae"] = np.mean(
            [abs(v[key]["false_link"] - 0.1) for v in cal.values()]
        )
    # Paired exploratory resampling unit is the animal, not a source or frame.
    b = np.random.default_rng(9421).integers(0, 8, (10000, 8))
    intervals = {}
    for key, m in [
        ("five", "at10"),
        ("five", "brier"),
        ("brownian", "rmse"),
        ("brownian", "at10"),
        ("brownian", "brier"),
    ]:
        delta = {i: v["continuous"][m] - v[key][m] for i, v in rows.items()}
        delta["15"] = (delta["15"] + delta.pop("25")) / 2
        z = np.array(list(delta.values()))
        intervals[key + "_" + m] = [
            z.mean(),
            *np.quantile(z[b].mean(1), [0.025, 0.975]),
        ]
    return dict(
        sigma=SIGMA,
        endpoint_sd=END_SD,
        draws=DRAWS,
        force=params.tolist(),
        results=rows,
        movie_mean=average(rows),
        animal_deltas=intervals,
        draws64=mc,
        calibration=cal,
        operating_points=means,
    )


def experiment(root):
    rb.acquire(root)
    cfg = mb.fit(jb.pr.measured(root, 10))
    net = rb.restore(json.loads((OUT / "residual_weights.json").read_text())["joint"])
    params = fit_force(root, cfg)
    val = continuous(root, 11, cfg, net, params)
    fixed = rb.threshold(val["continuous"], val["y"])
    rows, mc, blocks = {}, {}, {}
    for code in TEST:
        a = continuous(root, code, cfg, net, params)
        old = rb.dataset(root, code, cfg, 256, 91000 + code)
        np.testing.assert_array_equal(old["y"].numpy(), a["y"])
        rows[str(code)] = metrics(a, rb.predict(net, old, "joint")[0])
        if code in (19, 20):
            mc[str(code)] = metrics(continuous(root, code, cfg, net, params, k=64))
        early = continuous(root, code, cfg, net, params, split=0)
        late = continuous(root, code, cfg, net, params, split=1)
        blocks[code] = dict(
            early=early["continuous"], late=late["continuous"], y=late["y"]
        )
    return summary(params, rows, mc, blocks, fixed)


def figures(data):
    import matplotlib.pyplot as plt

    navy, teal, rust, grey = "#243956", "#008376", "#c14e29", "#67748b"

    def panels(titles):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.45))
        for i, (ax, title) in enumerate(zip(axes, titles)):
            ax.set_title(
                "ABC"[i] + "   " + title,
                loc="left",
                color=navy,
                fontsize=12,
                fontweight="bold",
                pad=12,
            )
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#bac5d1")
            ax.tick_params(length=0, labelsize=9.5, pad=5, colors=navy)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e7ed")
        fig.subplots_adjust(
            left=0.057, right=0.987, top=0.852, bottom=0.245, wspace=0.29
        )
        return fig, axes

    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=185, facecolor="white")
        plt.close(fig)

    def key(fig, ax):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=len(labels),
            loc="lower center",
            frameon=False,
            fontsize=10,
        )

    fig, (a, b, c) = panels(
        ["Path RMSE (pixels)", "Change in recovery (pp)", "False links (%)"]
    )
    pos = np.arange(len(TEST))
    for ax in (a, b, c):
        ax.set_xticks(pos, ["13", "14", "15a", "15b", "16", "17", "18", "19", "20"])
        ax.set_xlim(-0.52, len(pos) - 0.48)
    rows = list(data["results"].values())
    for name, color, marker, label in [
        ("brownian", grey, "s", "Brownian"),
        ("continuous", teal, "o", "IQ guidance"),
    ]:
        a.plot(
            pos, [z[name]["rmse"] for z in rows], marker, color=color, label=label, ms=6
        )
    diff = np.array([z["continuous"]["at10"] - z["five"]["at10"] for z in rows]) * 100
    b.axhline(0, color=grey, lw=1)
    b.bar(pos, diff, color=np.where(diff > 0, teal, rust), width=0.64)
    b.set_ylim(-1.8, 1.8)
    c.axhline(10, ls="--", lw=1.2, color=navy)
    for i, (name, color, marker, label) in enumerate(
        [
            ("frozen", grey, "s", "Fixed"),
            ("pooled", rust, "^", "Other mice"),
            ("adaptive", teal, "o", "Adapted"),
        ]
    ):
        c.plot(
            pos + (i - 1) * 0.18,
            [z[name]["false_link"] * 100 for z in data["calibration"].values()],
            marker,
            color=color,
            label=label,
            ms=5,
        )
    for ax in (a, c):
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(ax.get_position().x0 + ax.get_position().width / 2, 0),
            ncol=3,
            columnspacing=0.75,
            handletextpad=0.18,
            frameon=False,
            fontsize=9,
        )
    fig.text(
        0.515, 0.052, "IQ bridge minus five paths", ha="center", fontsize=9, color=navy
    )
    save(fig, "continuous_bridge")
    fig, (a, b, c) = panels(
        ["Path RMSE (µm)", "Link F1 on matched peaks (%)", "End-to-end link F1 (%)"]
    )
    movies = list(data["ultra"].values())
    for ax in (a, b, c):
        ax.set_xticks([0, 1], ["2.84 MHz", "7.24 MHz"])
        ax.set_xlim(-0.46, 1.46)
    for ax, metric, limits in [
        (a, "rmse_um", (148, 281)),
        (b, "f1", (49, 102)),
        (c, "all_f1", (31.8, 36.7)),
    ]:
        ax.set_ylim(*limits)
        for i, (name, color, label) in enumerate(
            [
                ("brownian", grey, "Brownian"),
                ("guided", teal, "Guided"),
                (
                    "offset" if ax == a else "no_shift",
                    rust,
                    "Time offset (A) or guidance removed with classifier fixed (B, C)",
                ),
            ]
        ):
            x = np.arange(2) + 0.26 * (i - 1)
            y = [
                (
                    v["conditional_position"][name][metric]
                    if ax == a
                    else 100 * v["links"][name][metric]
                )
                for v in movies
            ]
            ax.scatter(
                x,
                y,
                color=color,
                s=40,
                label=label,
                marker=["s", "o", "^"][i],
                zorder=3,
            )
            for j, v in zip(x, y):
                ax.annotate(
                    f"{v:.2f}" if ax == c else f"{v:.1f}",
                    (j, v),
                    xytext=(0, 8 if i != 1 else -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=color,
                    fontweight="bold" if i == 1 else "normal",
                )
    key(fig, b)
    save(fig, "ultra_bridge")


def save(data):
    (OUT / "continuous_bridge.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    figures(data)


def main(root, ultra):
    from . import ultra_bridge

    data = experiment(root)
    cfg = mb.fit(jb.pr.measured(root, 10))
    data["guidance_ablation"] = force_ablation(root, cfg)
    data["ultra"] = {str(k): ultra_bridge.evaluate(ultra, k) for k in (1, 2)}
    save(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
