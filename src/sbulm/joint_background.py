"""Empirical Bayes background and moving bubble fields in ULMShare IQ."""

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from scipy.special import logsumexp, expit

from . import proposal_risk as pr
from .proposal_risk import sg, hb, mb, cf, ap, N, H, OUT

tf = mb.tf
L = 25
NEW = {16: 168130494362, 17: 168380169002, 18: 178213661194}
IDS = {13: 13, 14: 14, 15: 15, 25: "15_acq2", 16: 16, 17: 17, 18: 18}


def compile_kernel(folder):
    lib = Path(folder) / "joint.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fno-strict-aliasing",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).decode
    fn.restype = None
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 14
    return fn


def decode(fn, args, i, y, e, ratio):
    k = len(y)
    x, v, r, t, theta, trust, anchor, data, gram, _ = args
    arrays = [
        x[i],
        v[i],
        r[i],
        t[i],
        theta,
        trust[i],
        anchor[i],
        data[i],
        gram,
        y,
        e,
        ratio,
    ]
    shapes = [(N, 2)] * 3 + [
        (N,),
        (6,),
        (N, 1),
        (N,),
        (H, L, L),
        (H, H, L, L),
        (k, N),
        (k, N, H, 2),
        (k,),
    ]
    types = [float] * 3 + [
        np.int32,
        float,
        float,
        complex,
        complex,
        complex,
        np.int32,
        float,
        float,
    ]
    if not k or any(
        a.shape != s or not np.isfinite(a).all() for a, s in zip(arrays, shapes)
    ):
        raise ValueError("Invalid array")
    ordered = np.sort(y, axis=1)
    if (
        not np.issubdtype(y.dtype, np.integer)
        or y.min() < 0
        or y.max() > N + H
        or np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] < N))
        or t[i].min() < 2
        or t[i].max() > H
        or np.any(t[i] != np.floor(t[i]))
    ):
        raise ValueError("Bad event")
    buf = [np.ascontiguousarray(a, dtype=d) for a, d in zip(arrays, types)]
    logw = np.empty(k)
    maps = np.zeros((H, L, L), complex)
    fn(k, *[a.ctypes.data for a in buf], logw.ctypes.data, maps.ctypes.data)
    if not np.isfinite(logw).all() or not np.isfinite(maps).all():
        raise FloatingPointError("Bad conditional mean")
    return logw, maps


def covariance(prefix):
    """Empirical 10-frame covariance per spatial frequency, with a nugget."""
    f = tf.fft(tf.tiles(prefix)).astype(complex)
    windows = np.lib.stride_tricks.sliding_window_view(f, 10, axis=1)
    z = windows.reshape(-1, L, L, 10).transpose(1, 2, 0, 3)
    emp = z.swapaxes(-2, -1) @ z.conj() / z.shape[2]
    spec = (abs(f) ** 2).mean((0, 1))
    return 0.95 * emp + (0.05 * spec + 0.1)[..., None, None] * np.eye(10), spec


def level(observed, power):
    """Use the observed outer three-pixel rim to estimate excess slow power."""
    u = np.maximum(abs(np.arange(L) - 12)[:, None], abs(np.arange(L) - 12))
    ratio = (abs(observed[..., u >= 10]) ** 2).mean((1, 2)) / power
    # Fixed dyadic bins allow clips with similar levels to share a factorization.
    return 2.0 ** np.rint(np.log2(np.maximum(1.0, ratio))).clip(0, 18) - 1


def augmented(model, scale):
    C, s = model
    slope = np.linspace(-1.0, 1.0, 10)
    return C + scale * s[..., None, None] * (1 + 0.04 * np.outer(slope, slope))


def operators(C, native):
    """Precision on observed frames and conditional missing-frame weights."""
    if not native:
        return np.linalg.inv(C[..., 4:, 4:]), None
    seen = [0, 1, 2, 3, 5, 6, 7, 8, 9]
    block = C[..., seen, :][..., seen]
    P = np.linalg.inv(block)
    W = np.einsum("...i,...ij->...j", C[..., 4, seen], P)
    return P, W


def cache(P, observed, psf, native):
    """Normal equations conditional on four prefix frames in the native test."""
    f = np.fft.fft2(observed)
    h = np.fft.fft2(psf)
    score = np.einsum("xyij,bjxy->bixy", P, f, optimize=True)
    ix = slice(1, None) if native else slice(None)
    matched = np.zeros((len(observed), H, L, L), complex)
    gram = np.zeros((H, H, L, L), complex)
    m = 5 if native else H
    matched[:, ix] = np.fft.ifft2(h.conj() * score[:, -m:])
    gram[ix, ix] = np.fft.ifft2(P[..., -m:, -m:].transpose(2, 3, 0, 1) * abs(h) ** 2)
    return matched, gram


def background_prediction(W, observed, signal):
    base = np.fft.ifft2(np.einsum("xyj,bjxy->bxy", W, np.fft.fft2(observed)))
    subtraction = np.fft.ifft2(
        np.einsum("xyj,bjxy->bxy", W[..., 4:], np.fft.fft2(signal[:, 1:]))
    )
    return base, base - subtraction + signal[:, 0]


def proposals(obs, cfg, scale, k, seed, native):
    geo = ap.geometry(*obs[:4])
    d = 0.2 * 0.8 ** np.arange(H)
    d[-1] = 0.8 ** (H - 1)
    duration = np.broadcast_to(d, (*geo.shape[:2], H))
    rng = np.random.default_rng(seed)
    if native:
        y = hb.draw_covers(geo, duration, k, rng)
        return y, np.zeros(y.shape[:2]), None
    z = obs[-1]
    alpha = H * scale / (1 + H * scale)
    filtered = z - alpha[:, None, None, None] * z.mean(1, keepdims=True)
    design, dur = hb.features((*obs[:-1], filtered), cfg)
    local = design @ sg.frozen()["params"]
    anchor = ap.marginal(local)
    # Draw half from each law and use the balance heuristic for a geometric prior.
    y = np.concatenate(
        [hb.draw_covers(g, d, k // 2, rng) for g, d in ((geo, duration), (local, dur))],
        axis=1,
    )

    def logprob(logits, prob):
        a = np.concatenate(
            [
                logits[:, :, :N],
                logits[:, :, N + 1 :],
                logits[:, :, N : N + 1] + np.log(prob.clip(min=1e-100)),
            ],
            axis=2,
        )
        return (
            pr.gather(torch.tensor(a), torch.tensor(y).long())
            - ap.partition(torch.tensor(logits))[:, None]
        ).numpy()

    ratio = np.log(2.0) - np.logaddexp(
        0.0, logprob(local, dur) - logprob(geo, duration)
    )
    return y, ratio, anchor


def infer(fn, model, cfg, obs, observed, seed, k, native=False, static=False):
    if k < 2 or k % 2 or not np.isfinite(observed).all():
        raise ValueError("Expected finite observations and even budget")
    scale = level(observed, model[1].mean())
    labels, ratio, anchor = proposals(obs, cfg, scale, k, seed, native)
    args = list(mb.arrays(obs, cfg, (None, None)))
    rng = np.random.default_rng(seed + 30000)
    logw = np.empty_like(ratio)
    signal = np.empty((len(scale), H, L, L), complex)
    background = np.empty((len(scale), L, L), complex)
    combined = np.empty_like(background)
    for a in np.unique(scale):
        ids = np.where(scale == a)[0]
        if static:
            if native:
                raise ValueError("Static ablation is for injection only")
            P = (np.eye(H) - 1 / H) / cfg["spectrum"][..., None, None]
            W = None
        else:
            P, W = operators(augmented(model, a), native)
        score, gram = cache(P, observed[ids], cfg["psf"], native)
        args[8] = gram
        for j, i in enumerate(ids):
            args[7] = {i: score[j]}
            logw[i], signal[i] = decode(
                fn, args, i, labels[i], rng.standard_normal((k, N, H, 2)), ratio[i]
            )
        signal[ids] = np.fft.ifft2(np.fft.fft2(signal[ids]) * np.fft.fft2(cfg["psf"]))
        if native:
            background[ids], combined[ids] = background_prediction(
                W, observed[ids], signal[ids]
            )
    p, ess = pr.summaries(labels, logw)
    stats = dict(
        ess=ess.mean(),
        median_ess=np.median(ess),
        fraction_adapted=np.mean(scale > 0),
        levels=scale.tolist(),
        max_excess=max(0.0, float(p[:, :, :N].sum(1).max() - 1)),
    )
    if native:
        # Unit prior odds conditional on supplied peak lists. Evidence is a diagnostic
        # because the lists and the empirical nuisance scale also come from the IQ.
        logbf = logsumexp(logw, axis=1) - np.log(k)
        active = expit(logbf)
        stats.update(active=active.mean(), logbf=logbf.tolist())
        return (
            dict(
                background=background,
                forced=combined,
                optional=background + active[:, None, None] * (combined - background),
            ),
            stats,
        )
    return (
        dict(
            adaptive_local=anchor,
            joint=p,
            hybrid=sg.mix(anchor, p, pr.ess_gate(ess, k)),
        ),
        signal,
        stats,
    )


def old_gate(fn, obs, cfg, seed, center):
    if center:
        z = obs[-1]
        obs = (*obs[:-1], z - z.mean(1, keepdims=True))
    data = sg.generate(fn, obs, cfg, seed)
    q, ess = hb.predict(data, sg.frozen()["joint"])
    return sg.mix(hb.local(data), q, pr.ess_gate(ess, sg.BANK))


def evaluate(pred, y):
    n = len(y)
    boot = np.vstack(
        [np.ones(n), np.random.default_rng(915).multinomial(n, np.full(n, 1 / n), 2000)]
    )
    metrics, raw, matched = {}, {}, {}
    for key, p in pred.items():
        metrics[key], raw[key] = cf.marginal_metrics(p, y)
        rate = hb.matched(p, y, boot, True)[:, 1]
        matched[key] = rate
        metrics[key]["at10"] = hb.paired_interval(rate)
    intervals = {}
    for key in ("joint", "hybrid"):
        if key not in pred:
            continue
        intervals[key] = cf.paired(raw, key)
        for control, row in intervals[key].items():
            row["at10"] = hb.paired_interval(matched[key] - matched[control])
    return dict(metrics=metrics, intervals=intervals)


def errors(pred, target, group=1):
    """Relative squared errors with paired clip groups (native) or scenes."""

    def power(z):
        return (abs(z[..., 5:20, 5:20]) ** 2).reshape(len(z) // group, -1).sum(1)

    den = power(target)
    boot = np.vstack(
        [
            np.ones(len(den)),
            np.random.default_rng(620).multinomial(
                len(den), np.full(len(den), 1 / len(den)), 2000
            ),
        ]
    )
    out = {key: boot @ power(z - target) / (boot @ den) for key, z in pred.items()}
    return dict(
        nmse={key: hb.paired_interval(v) for key, v in out.items()},
        differences={
            f"{i}_minus_{j}": hb.paired_interval(a - b)
            for i, a in out.items()
            for j, b in out.items()
            if i != j
        },
    )


def native(fn, model, cfg, movie, code, k):
    clips = tf.tiles(movie[48:88]).reshape(-1, 10, L, L)
    observed = np.delete(clips, 4, axis=1)
    pred, stats = infer(
        fn, model, cfg, pr.native_obs(clips), observed, 94000 + code, k, True
    )
    pred["interpolation"] = (clips[:, 3] + clips[:, 5]) / 2
    _, W = operators(model[0], True)
    pred["stationary"] = np.fft.ifft2(
        np.einsum("xyj,bjxy->bxy", W, np.fft.fft2(observed))
    )
    return dict(stats=stats, **errors(pred, clips[:, 4], 4))


def run(root, code, cfg, fn, old, n=256, k=1024):
    j = IDS[code]
    movie = tf.split_movie(np.load(root / f"iq{j}.npy"))
    model = covariance(movie[:48])
    test, adapted = sg.prepare(root, j, cfg)
    z = native(fn, model, adapted, movie, code, k // 2)
    print(
        code,
        "native",
        {key: round(v[0], 6) for key, v in z["nmse"].items()},
        flush=True,
    )
    obs, truth = sg.simulate(test, 91000 + code, n)
    pred, signal, stats = infer(fn, model, adapted, obs, obs[-1], 93000 + code, k)
    ablation = compare_background(fn, model, adapted, obs, truth, code, test, k, signal)
    split = ablation.pop("separation")
    print(code, "separation", split["nmse"]["joint"], stats["median_ess"], flush=True)
    pred["original"] = old_gate(old, obs, adapted, 92000 + code, False)
    pred["centered"] = old_gate(old, obs, adapted, 92000 + code, True)
    result = evaluate(pred, truth[0])
    geo = ap.marginal(ap.geometry(*obs[:4]))
    result["geometry"] = evaluate(dict(geometry=geo), truth[0])["metrics"]["geometry"]
    print(
        code,
        "injected",
        {
            key: (round(v["brier"], 5), round(v["at10"][0], 5))
            for key, v in result["metrics"].items()
        },
        flush=True,
    )
    return dict(
        native=z,
        association=result,
        separation=split,
        sampling=stats,
        ablation=ablation,
    )


def compare_background(fn, model, adapted, obs, truth, code, test, k, signal):
    # Same proposals, gain prior, innovations and PSF. Change only the background.
    preds, baseline, stats = infer(
        fn, model, adapted, obs, obs[-1], 93000 + code, k, static=True
    )
    # The replay with zero stamps uses the same RNG and never enters inference.
    blank, ref = sg.simulate(
        dict(test, psf=np.zeros_like(test["psf"])), 91000 + code, len(signal)
    )
    for x, y in zip(truth, ref):
        np.testing.assert_equal(x, y)
    injected = obs[-1] - blank[-1]
    fields = dict(static=baseline, joint=signal)
    # No bright event before frame two. This first-frame estimate is smoothed
    # using all six measurements, including the first one.
    weak = errors({key: z[:, 0] for key, z in fields.items()}, injected[:, 0])
    result = cf.marginal_metrics(preds["joint"], truth[0])[0]
    split = errors(
        dict(
            joint=signal,
            zero=np.zeros_like(signal),
            demeaned=obs[-1] - obs[-1].mean(1, keepdims=True),
        ),
        injected,
    )
    return dict(
        separation=split,
        all_frames=errors(fields, injected),
        weak=weak,
        static=result,
        static_median_ess=stats["median_ess"],
    )


def load_movie(root, code):
    if code in NEW:
        # Scope the extension to the range reader so the old benchmark stays fixed.
        previous = pr.SIZES.copy()
        try:
            pr.SIZES[code] = NEW[code]
            pr.acquire(root, code)
        finally:
            pr.SIZES.clear()
            pr.SIZES.update(previous)
    elif code == 25:
        pr.acquire(root, 15, 2)
    else:
        pr.acquire(root, code)


def figures(rows):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    navy, teal, orange = "#244d73", "#00786b", "#be4f1c"
    names = ["13", "14", "15a", "15b", "16", "17", "18"]
    x = np.arange(len(names))
    data = [rows[str(i)] for i in IDS]
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelcolor": "#293d53",
            "text.color": "#192d40",
            "axes.edgecolor": "#a5b3be",
        }
    )

    def panels(titles):
        f, axes = plt.subplots(
            1, len(titles), figsize=(12.8, 3.75), layout="constrained"
        )
        for a, title in zip(axes, titles):
            a.set_title(title, loc="left", fontweight="bold", pad=12, fontsize=11.5)
            a.set_axisbelow(True)
            a.grid(axis="y", color="#d9e1e8", lw=0.7)
            a.tick_params(length=0, pad=5)
            a.set_xticks(x, names)
            a.set_xlim(-0.5, 6.5)
            a.axvspan(3.5, 6.5, color="#edf2f6", zorder=-2)
            a.set_xlabel("ULMShare mouse", labelpad=6)
        return f, axes

    def points(a, values, color, fmt, label, offset=0):
        a.plot(x + offset, values, fmt, color=color, label=label, ms=6)

    def intervals(a, values, color):
        m, lo, hi = np.array(values).T
        a.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", color=color, capsize=4, lw=1.6)
        a.axhline(0, lw=1, ls="--", color="#5b6570")
        a.margins(y=0.15)

    fig, (a, b) = panels(
        ["A   Missing native IQ frame", "B   Does the bubble component help?"]
    )
    for key, name, col, fmt, dx in [
        ("background", "Background only", navy, "D", -0.2),
        ("forced", "Forced bubbles", orange, "s", 0),
        ("optional", "Optional bubbles", teal, "o", 0.2),
    ]:
        vals = [r["native"]["nmse"] for r in data]
        points(a, [v[key][0] / v["interpolation"][0] for v in vals], col, fmt, name, dx)
    a.axhline(1, lw=1, ls="--", color="#5b6570")
    a.set_ylabel("Error relative to interpolation")
    a.margins(y=0.2)
    a.legend(
        frameon=False,
        loc="upper left",
        ncol=3,
        fontsize=9,
        columnspacing=0.9,
        handletextpad=0.3,
        handlelength=1.1,
    )
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.12 * (hi - lo))
    intervals(
        b,
        [
            np.array(r["native"]["differences"]["optional_minus_background"])
            / r["native"]["nmse"]["interpolation"][0]
            for r in data
        ],
        teal,
    )
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    b.set_ylabel("Error change / interpolation error")
    fig.savefig(OUT / "joint_native.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, (a, b, c) = panels(
        [
            "A   Isolated bubble field",
            "B   First frame, weak echoes only",
            "C   Correctly linked returns",
        ]
    )
    for axis, group in [(a, "all_frames"), (b, "weak")]:
        for name, col, fmt, label, dx in [
            ("static", navy, "s", "Static", -0.11),
            ("joint", teal, "o", "Dynamic", 0.11),
        ]:
            m, lo, hi = np.array([r["ablation"][group]["nmse"][name] for r in data]).T
            axis.errorbar(
                x + dx,
                m,
                yerr=[m - lo, hi - m],
                color=col,
                fmt=fmt,
                label=label,
                capsize=3,
            )
        axis.set_ylabel("Normalized squared error")
        axis.set_yscale("log")
        ticks = (
            [0.125, 0.25, 0.5, 1.0, 2.0]
            if group == "all_frames"
            else [0.35, 0.5, 1.0, 2.0, 4.0]
        )
        axis.set_yticks(ticks, [str(x) for x in ticks])
        axis.set_ylim((0.105, 3.8) if group == "all_frames" else (0.315, 8.0))
        axis.minorticks_off()
        axis.legend(
            loc="upper left", ncol=2, frameon=False, fontsize=9, handlelength=1.1
        )
    points(
        c,
        [r["association"]["geometry"]["at10"][0] for r in data],
        "#847893",
        "x",
        "Geometry",
        -0.29,
    )
    for key, name, col, fmt, dx in [
        ("centered", "Centered", navy, "s", -0.095),
        ("joint", "Joint", orange, "^", 0.095),
        ("hybrid", "Hybrid", teal, "o", 0.29),
    ]:
        points(
            c,
            [r["association"]["metrics"][key]["at10"][0] for r in data],
            col,
            fmt,
            name,
            dx,
        )
    c.set_ylabel("Recovery at 10% false links")
    c.set_yticks(np.arange(0, 0.19, 0.03))
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    c.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.8,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.0,
        handletextpad=0.3,
    )
    c.set_ylim(0.0, c.get_ylim()[1] * 1.35)
    fig.savefig(OUT / "joint_separation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(rows):
    data = dict(
        seeds={str(v): k for k, v in IDS.items()},
        results={str(v): rows[str(k)] for k, v in IDS.items()},
        scenes=256,
        clips=256,
        draws=1024,
        native_draws=512,
        intervals="Point estimate, lower and upper paired bootstrap percentiles (95%)",
    )
    (OUT / "joint_background.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    figures(rows)


def main(root):
    cfg = mb.fit(pr.measured(root, 10))
    rows = {}
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_kernel(folder)
        old = hb.compile_scores(folder)
        for code in IDS:
            load_movie(root, code)
            rows[str(code)] = run(root, code, cfg, fn, old)
    save(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
