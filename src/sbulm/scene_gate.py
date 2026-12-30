"""Choose the strength of the shared-field correction from observed IQ."""

from pathlib import Path
import sys
import json
import tempfile
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from . import hybrid_bridge as hb
from .hybrid_bridge import lc, ap, mb, cf, measured, phase_pool, N, H, OUT

BANK = 1024


def frozen():
    return json.loads((OUT / "hybrid_bridge.json").read_text())["fit"]


def prepare(root, j, cfg):
    movie = mb.tf.split_movie(np.load(root / f"iq{j}.npy"))
    prefix = hb.donors(movie[:48])
    test = hb.donors(movie[48:])
    psf = np.zeros_like(cfg["psf"])
    psf[:9, :9] = prefix["psf"]
    spectrum = (abs(mb.tf.fft(mb.tf.tiles(movie[:48]))) ** 2).mean((0, 1)) + 0.1
    return test, dict(cfg, psf=np.roll(psf, (-4, -4), axis=(0, 1)), spectrum=spectrum)


def batches(root, j, cfg):
    test, adapted = prepare(root, j, cfg)
    if j != 10:
        yield "fresh", test, adapted, 90100 + j, 512
        return
    # Training variation is deliberately restricted to mouse 10.
    # Four chronological groups, two whole-movie groups and two stress groups.
    whole = measured(root, 10)
    z, x = np.mgrid[-4:5, -4:5]
    for k in range(8):
        domain = test if k < 4 or k >= 6 else whole
        model = adapted if domain is test else cfg
        if k >= 6:
            # Unknown phase gradient in the renderer and scale error in the model.
            domain = dict(
                domain,
                psf=domain["psf"] * np.exp(1j * (0.27 * z + (-1) ** k * 0.19 * x)),
            )
            model = dict(model, spectrum=model["spectrum"] * (0.60 if k == 6 else 1.50))
        yield "train" + str(k), domain, model, 90200 + k, 256


def simulate(domain, seed, n):
    return lc.simulate(
        domain,
        phase_pool(domain),
        n,
        N,
        "switch",
        np.random.default_rng(seed),
        (0, len(domain["iq"])),
    )


def generate(fn, obs, cfg, seed):
    fit = frozen()
    design, dur = hb.features(obs, cfg)
    labels, scores = hb.bank(fn, obs, cfg, design, dur, fit["params"], BANK, seed)
    return dict(
        design=design,
        duration=dur,
        params=fit["params"],
        labels=labels,
        scores=scores,
        t=obs[2],
    )


GROUPS = {
    "local": ["entropy", "lead", "exit", "ambiguity"],
    "acoustics": [
        "history",
        "coherence",
        "relative_power",
        "psf_overlap",
        "psf_alignment",
        "alignment_spread",
        "echo_strength",
    ],
    "bank": [
        "log_ess",
        "largest_weight",
        "weight_entropy",
        "field_spread",
        "interaction_spread",
        "disagreement",
        "confidence_shift",
    ],
}


def acoustic_features(obs, cfg):
    """No renderer parameters, future identities or target labels are inputs."""
    x, v, t, r, ref, y = obs
    b = len(x)
    history = abs(ref.mean(-1)).mean(1)

    def energy(q):
        return np.mean(abs(q) ** 2, axis=(-1, -2))

    tile = y[:, :, 5:20, 5:20].astype(complex)
    a, c = tile[:, 1:], tile[:, :-1]
    coherence = (
        abs((a * c.conj()).mean((-1, -2))) / np.sqrt(energy(a) * energy(c) + 1.0e-10)
    ).mean(1)
    outer = np.ones((25, 25), bool)
    outer[5:20, 5:20] = False
    power = np.log(
        (energy(tile).mean(1) + 1.0e-8)
        / ((abs(y[:, :, outer]) ** 2).mean((1, 2)) + 1.0e-8)
    )
    # Overlap of extrapolated point responses on frames one and two.
    psf = cfg["psf"]
    ac = abs(np.fft.ifft2(abs(np.fft.fft2(psf)) ** 2))
    i, j = np.triu_indices(N, 1)
    pos = x[:, None] + np.arange(1, 3)[:, None, None] * v[:, None]
    u = np.rint(pos[:, :, i] - pos[:, :, j]).astype(int) % 25
    overlap = (ac[u[..., 0], u[..., 1]] / ac[0, 0]).mean((1, 2))
    # Fit an unknown complex amplitude at each candidate event. Use
    # bilinear alignment and a background level estimated within the clip.
    from scipy.ndimage import map_coordinates

    dz, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    center = 12 + np.rint(r).astype(int)
    row = np.arange(b)[:, None, None]
    z = center[:, :, 0, None] + dz
    l = center[:, :, 1, None] + dx
    if min(z.min(), l.min()) < 0 or max(z.max(), l.max()) >= 25:
        raise ValueError("Candidate patch outside the 25 by 25 tile")
    residual = y - y.mean(1, keepdims=True)
    crop = residual[row, t[:, :, None] - 1, z, l]
    h = map_coordinates(
        psf,
        [z - 12 - r[:, :, 0, None], l - 12 - r[:, :, 1, None]],
        order=1,
        mode="grid-wrap",
    )
    inner = abs((h.conj() * crop).sum(-1))
    norm = (abs(h) ** 2).sum(-1)
    align = inner / np.sqrt(norm * (abs(crop) ** 2).sum(-1) + 1.0e-10)
    strength = np.log1p(inner / (norm + 1.0e-8))
    return np.column_stack(
        [
            history,
            coherence,
            power,
            overlap,
            align.mean(1),
            align.std(1),
            strength.mean(1),
        ]
    )


def describe(obs, cfg, data):
    p = hb.local(data)
    stat = hb.statistics(data["labels"], obs[2], data["scores"])
    w = hb.weights(stat, frozen()["joint"]["beta"])
    q = hb.aggregate(hb.index_array(data["labels"]), w)

    def entropy(a):
        return -(a * np.log(a.clip(min=1.0e-100))).sum(-1)

    sorted_p = np.sort(p, axis=2)
    local = np.column_stack(
        [
            entropy(p).mean(1),
            sorted_p[:, :, -1].mean(1),
            p[:, :, -1].mean(1),
            (sorted_p[:, :, -1] - sorted_p[:, :, -2]).mean(1),
        ]
    )
    cross = stat[:, :, 0] - stat[:, :, 1]
    diagnostics = np.column_stack(
        [
            -np.log((w * w).sum(1) * w.shape[1]),
            w.max(1),
            entropy(w) - np.log(w.shape[1]),
            np.log1p(stat[:, :, 0].std(1)),
            np.log1p(cross.std(1)),
            0.5 * abs(q - p).sum(2).mean(1),
            (q.max(2) - p.max(2)).mean(1),
        ]
    )
    features = np.column_stack([local, acoustic_features(obs, cfg), diagnostics])
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite gate inputs")
    return features, p, q


def quadratic(p, q, y):
    # For one scene the mean over sources is C - 2*B*w + A*w**2.
    delta = q - p
    error = np.eye(N + 2)[y] - p

    def dot(u, v):
        return (u * v).sum(-1).mean(-1)

    return dot(delta, delta), dot(error, delta), dot(error, error)


def mix(p, q, w):
    w = np.asarray(w)
    if not np.all((0 <= w) & (w <= 1)):
        raise ValueError("Invalid mixing probability")
    return (1 - w[..., None, None]) * p + w[..., None, None] * q


def constant(a, b):
    return float(np.clip(b.sum() / max(a.sum(), 1.0e-14), 0.0, 1.0))


def fit_gate(x, a, b, reg):
    mu = x.mean(0)
    scale = x.std(0).clip(min=1.0e-6)
    z = np.clip((x - mu) / scale, -4.0, 4.0)

    def objective(t):
        w = expit(z @ t[1:] + t[0])
        score = (w * (a * w - 2 * b)).mean() + 0.5 * reg * (t[1:] @ t[1:])
        u = 2 * (a * w - b) * w * (1 - w) / len(w)
        return score, np.r_[u.sum(), u @ z + reg * t[1:]]

    initial = constant(a, b)
    result = minimize(
        objective,
        np.r_[np.log((initial + 0.01) / (1.01 - initial)), np.zeros(x.shape[1])],
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1.0e-13, gtol=1.0e-8),
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(
        mean=mu.tolist(), scale=scale.tolist(), coef=result.x.tolist(), penalty=reg
    )


def gate(x, model):
    z = np.clip((x - np.asarray(model["mean"])) / model["scale"], -4.0, 4.0)
    return expit(z @ model["coef"][1:] + model["coef"][0])


def train(groups):
    sizes = [len(g[0]) for g in groups]
    fold = np.repeat(np.arange(len(groups)), sizes)
    x, p, q, y = [np.concatenate(g) for g in zip(*groups)]
    a, b, c = quadratic(p, q, y)
    result = dict(names=sum(GROUPS.values(), []), constant=constant(a, b), sizes=sizes)
    for name, cols in [
        ("adaptive", np.arange(x.shape[1])),
        ("ess", np.array([result["names"].index("log_ess")])),
        ("no_bank", np.arange(len(GROUPS["local"]) + len(GROUPS["acoustics"]))),
    ]:
        xx = x[:, cols]
        trials = []
        for penalty in [1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 0.1]:
            losses = []
            for j in range(len(groups)):
                k = fold != j
                model = fit_gate(xx[k], a[k], b[k], penalty)
                w = gate(xx[~k], model)
                losses.append((c[~k] + w * (a[~k] * w - 2 * b[~k])).mean())
            trials.append(dict(penalty=penalty, brier=np.mean(losses), blocks=losses))
        best = min(trials, key=lambda t: t["brier"])
        result[name] = dict(
            fit_gate(xx, a, b, best["penalty"]), cols=cols.tolist(), cv=trials
        )
    return result


def predict(x, model, method="adaptive"):
    params = model[method]
    return gate(x[:, params["cols"]], params)


def evaluate(group, model, include_rates=True):
    x, p, q, y = group
    a, b, c = quadratic(p, q, y)
    w = predict(x, model)
    weights = dict(
        local=0.0,
        full=1.0,
        half=0.5,
        constant=model["constant"],
        ess=predict(x, model, "ess"),
        no_bank=predict(x, model, "no_bank"),
        adaptive=w,
    )
    n = len(p)
    boot = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(907).multinomial(n, np.full(n, 1.0 / n), 2000),
        ]
    )

    def interval(v):
        return hb.paired_interval(boot @ v / n)

    results, risks, rates = {}, {}, {}
    for name, value in weights.items():
        prob = mix(p, q, value)
        scores, raw = cf.marginal_metrics(prob, y)
        scores["weight"] = float(np.mean(value))
        scores["marginal_nll"] = -np.log(
            np.take_along_axis(prob, y[..., None], axis=-1).clip(min=1.0e-12)
        ).mean()
        scores["excess"] = float(max(0.0, prob[:, :, :N].sum(1).max() - 1.0))
        risks[name] = raw[:, 2]
        np.testing.assert_allclose(
            risks[name], c + value * (a * value - 2 * b), atol=1.0e-12
        )
        if include_rates and name in (
            "local",
            "full",
            "half",
            "constant",
            "ess",
            "adaptive",
        ):
            rates[name] = hb.matched(prob, y, boot, True)
            scores["at40"], scores["at10"] = rates[name][0]
        results[name] = scores
    # Expected risk of a uniformly permuted coefficient vector, analytically.
    risks["permuted"] = c + a * np.mean(w**2) - 2 * b * w.mean()
    risks["mean"] = c + a * w.mean() ** 2 - 2 * b * w.mean()
    ref = constant(a, b)
    risks["oracle_constant"] = c + a * ref**2 - 2 * b * ref
    best = np.clip(b / a.clip(min=1.0e-14), 0.0, 1.0)
    risks["oracle_scene"] = c + best * (a * best - 2 * b)
    differences = {}
    for name, risk in risks.items():
        if name == "adaptive":
            continue
        row = dict(brier=interval(risks["adaptive"] - risk))
        if name in rates:
            d = rates["adaptive"] - rates[name]
            row.update(
                at40=hb.paired_interval(d[:, 0]), at10=hb.paired_interval(d[:, 1])
            )
        differences[name] = row
    bins = []
    for idx in np.array_split(np.argsort(w), 5):
        bins.append(
            dict(
                weight=w[idx].mean(),
                optimal=constant(a[idx], b[idx]),
                physics_minus_local=np.mean(a[idx] - 2 * b[idx]),
                ess=np.mean(np.exp(x[idx, model["names"].index("log_ess")]) * BANK),
            )
        )
    return dict(
        models=results,
        delta=differences,
        risk={k: v.mean() for k, v in risks.items()},
        oracle_constant=ref,
        weight_quantiles=np.quantile(w, [0.1, 0.5, 0.9]).tolist(),
        bins=bins,
    )


def key_metrics(result):
    for name, z in result["models"].items():
        print(
            name,
            *[
                round(float(a), 5)
                for a in [
                    z["weight"],
                    z["brier"],
                    z["calibration"]["ece"],
                    z.get("at10", 0.0),
                    z.get("at40", 0.0),
                ]
            ],
            flush=True,
        )


def stability(fn, obs, cfg, group, model, j, n=192):
    # Independent second bank on exactly the same observations. Its first
    # quarter is the smaller bank, to isolate the effect of particle count.
    obs = mb.subset(obs, slice(n))
    fit = frozen()
    design, dur = hb.features(obs, cfg)
    labels, scores = hb.bank(
        fn, obs, cfg, design, dur, fit["params"], BANK * 4, 90400 + j
    )
    x, p, q, y = [z[:n] for z in group]
    pilot = predict(x, model, "ess")
    idx = np.random.default_rng(905).integers(n, size=(3000, n))
    result = {}
    for k in [BANK, 4 * BANK]:
        data = dict(
            design=design,
            params=fit["params"],
            labels=labels[:, :k],
            scores=scores[:, :k],
        )
        xx, p2, q2 = describe(obs, cfg, data)
        np.testing.assert_allclose(p, p2, atol=1.0e-10)
        a, b, c = quadratic(p, q2, y)
        live = predict(xx, model, "ess")
        weights = dict(half=0.5, full=1.0, pilot=pilot, live=live)
        risks = {name: c + w * (w * a - 2 * b) for name, w in weights.items()}

        def ci(d):
            return [d.mean(), *np.quantile(d[idx].mean(1), [0.025, 0.975])]

        result[str(k)] = dict(
            n=n,
            correlation=np.corrcoef(live, pilot)[0, 1],
            brier={name: v.mean() for name, v in risks.items()},
            live_minus_pilot=ci(risks["live"] - risks["pilot"]),
            live_minus_half=ci(risks["live"] - risks["half"]),
            pilot_minus_half=ci(risks["pilot"] - risks["half"]),
        )
    return result


def sample(fn, obs, cfg, model, seed=901, method="adaptive"):
    """Generate an exclusive trajectory draw and return scene marginals.

    The local branch draws an independent cover, since the decision itself
    depends on the proposal bank. The field branch resamples a whole draw.
    """
    fit = frozen()
    data = generate(fn, obs, cfg, seed)
    x, p, q = describe(obs, cfg, data)
    w = predict(x, model, method)
    prob = mix(p, q, w)
    stat = hb.statistics(data["labels"], obs[2], data["scores"])
    weights = hb.weights(stat, fit["joint"]["beta"])
    # Replay the innovation RNG stream to avoid storing all continuous paths.
    rng = np.random.default_rng(seed)
    logits = data["design"] @ fit["params"]
    labels = hb.draw_covers(logits, data["duration"], BANK, rng)
    np.testing.assert_array_equal(labels, data["labels"])
    choice = np.random.default_rng(np.random.SeedSequence([seed, 90]))
    selected = hb.draw_covers(logits, data["duration"], 1, choice)[:, 0]
    noise = choice.normal(size=(len(x), N, H, 2))
    use_field = choice.random(len(x)) < w
    for i, wi in enumerate(weights):
        e = rng.standard_normal((BANK, N, H, 2))
        if use_field[i]:
            k = choice.choice(BANK, p=wi)
            selected[i], noise[i] = labels[i, k], e[k]
    return dict(
        options=selected,
        paths=hb.paths(obs, selected, noise),
        probabilities=prob,
        field_weight=w,
        field_draw=use_field,
    )


def group(obs, truth, cfg, data):
    return (*describe(obs, cfg, data), truth[0])


def main(root):
    cfg = mb.fit(measured(root, 10))
    with tempfile.TemporaryDirectory() as f:
        fn = hb.compile_scores(f)
        groups = []
        for name, m, setting, seed, n in batches(root, 10, cfg):
            obs, truth = simulate(m, seed, n)
            groups.append(
                group(obs, truth, setting, generate(fn, obs, setting, 100000 + seed))
            )
        model = train(groups)
        tests = {}
        for j in [11, 12]:
            name, m, setting, seed, n = next(batches(root, j, cfg))
            obs, truth = simulate(m, seed, n)
            fresh = group(
                obs, truth, setting, generate(fn, obs, setting, 100000 + seed)
            )
            r = dict(
                fresh=evaluate(fresh, model),
                stability=stability(fn, obs, setting, fresh, model, j),
            )
            for repeat, name in enumerate(["split", "confirm"]):
                obs, truth, settings, _ = hb.split_data(
                    root, j, cfg, repeat=bool(repeat)
                )
                setting = settings["both"]
                data = generate(fn, obs, setting, (8980 if repeat else 8910) + j)
                r[name] = evaluate(group(obs, truth, setting, data), model)
            obs, truth = mb.replay(measured(root, j), j)
            data = generate(fn, obs, cfg, 899000 + j * 1000)
            r["replay"] = evaluate(group(obs, truth, cfg, data), model)
            tests[str(j)] = r
    save(model, tests)


def save(model, tests):
    result = dict(model=model, tests=tests, bank=BANK)
    (OUT / "scene_gate.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    figure(result)


def figure(data):
    import matplotlib.pyplot as plt

    navy, copper, teal = "#214b72", "#bc4e18", "#047566"
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#293d53",
            "text.color": "#192d40",
            "axes.edgecolor": "#a5b3be",
        }
    )
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(12.7, 3.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.0, 1.16, 1.05]},
    )
    for ax, title in zip(
        (a, b, c),
        [
            "A   Weight from ESS alone",
            "B   Adaptive vs 50:50",
            "C   Identity at 10% false links",
        ],
    ):
        ax.set_title(title, fontsize=11.6, pad=14, fontweight="bold", loc="left")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax == b else "y", color="#d8e0e6", lw=0.7)
    model = data["model"]["ess"]
    size = data["bank"]
    ess = np.geomspace(1, size, 300)
    mid = size * np.exp(
        model["mean"][0] - model["scale"][0] * model["coef"][0] / model["coef"][1]
    )
    a.set_xscale("log", base=2)
    a.plot(ess, gate(np.log(ess[:, None] / size), model), lw=2.7, color=teal)
    a.plot([1, mid, mid], [0.5, 0.5, 0], ls="--", color="#78828a")
    a.scatter([mid], [0.5], s=42, zorder=3, color=teal)
    a.text(mid * 1.35, 0.41, f"ESS = {mid:.1f}", fontsize=10, color=teal)
    ticks = [1, 4, 16, 64, 256, 1024]
    a.set(
        xlim=(0.9, size * 1.2),
        ylim=(0, 1.05),
        xticks=ticks,
        xticklabels=ticks,
        ylabel="Field weight",
        xlabel="Effective sample size (1,024 draws)",
    )
    cases = ["fresh", "split", "confirm", "replay"]
    b.axvline(0, color="#486078", ls="--", lw=1)
    b.set(
        yticks=np.arange(4),
        yticklabels=["Fresh", "Earlier split", "Repeat", "Replay"],
        ylim=(4.3, -0.55),
        xlabel="Change in Brier score",
    )
    b.spines["left"].set_visible(False)
    b.axhspan(-0.5, 0.5, color="#eef3f8", zorder=-1)
    for i, (j, color) in enumerate([("11", navy), ("12", copper)]):
        r = data["tests"][j]
        delta, lo, hi = np.array([r[k]["delta"]["half"]["brier"] for k in cases]).T
        b.errorbar(
            delta,
            np.arange(4) + 0.13 * (2 * i - 1),
            xerr=[delta - lo, hi - delta],
            fmt=["o", "s"][i],
            capsize=3,
            color=color,
            label="Mouse " + j,
            ms=5,
        )
        names = ["local", "half", "ess", "adaptive"]
        val = np.array([r["fresh"]["models"][name]["at10"] * 100 for name in names])
        pos = np.arange(4) + 0.18 * (2 * i - 1)
        c.bar(pos, val, 0.34, color=color)
        for px, py in zip(pos, val):
            c.text(px, py + 0.25, f"{py:.1f}", fontsize=8.5, ha="center", color=color)
    b.legend(
        loc="lower center",
        frameon=False,
        ncol=2,
        fontsize=9.5,
        columnspacing=0.8,
        handletextpad=0.1,
    )
    c.set(
        xticks=range(4),
        xticklabels=["Local", "50:50", "ESS", "Adaptive"],
        ylabel="Correct returns (%)",
        ylim=(0, 15.8),
    )
    fig.savefig(OUT / "scene_gate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
