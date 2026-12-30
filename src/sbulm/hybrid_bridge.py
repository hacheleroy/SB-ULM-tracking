"""Local exclusive covers, continuous paths and a tempered shared IQ likelihood."""

import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
import torch

from . import moving_bridge as mb
from .moving_bridge import cf, lc, ap, measured, phase_pool, H, N, D, OUT


def compile_scores(folder):
    lib = Path(folder) / "hybrid.so"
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
    fn = ctypes.CDLL(str(lib)).bridge_scores
    fn.restype = None
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 12
    return fn


def field_scores(fn, args, index, labels, e):
    n = len(labels)
    if (
        labels.shape != (n, N)
        or e.shape != (n, N, H, 2)
        or not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
        or labels.max() >= D
    ):
        raise ValueError("Invalid option or path")
    ids = np.sort(labels, axis=1)
    if np.any((ids[:, :-1] == ids[:, 1:]) & (ids[:, 1:] < N)):
        raise ValueError("Reused detection")
    x, v, r, t, theta, trust, anchor, data, gram, _ = args
    items = [
        x[index],
        v[index],
        r[index],
        t[index],
        theta,
        trust[index],
        anchor[index],
        data[index],
        gram,
        labels,
        e,
    ]
    shapes = [
        (N, 2),
        (N, 2),
        (N, 2),
        (N,),
        (6,),
        (N, 1),
        (N,),
        (H, 25, 25),
        (H, H, 25, 25),
        (n, N),
        (n, N, H, 2),
    ]
    buffers = [
        np.ascontiguousarray(a, dtype=d)
        for a, d in zip(
            items,
            [
                float,
                float,
                float,
                np.int32,
                float,
                float,
                complex,
                complex,
                complex,
                np.int32,
                float,
            ],
        )
    ]
    if (
        any(
            a.shape != shape or not np.isfinite(a).all()
            for a, shape in zip(buffers, shapes)
        )
        or not ((buffers[3] >= 2) & (buffers[3] <= H)).all()
    ):
        raise ValueError("Bad field inputs")
    out = np.empty((n, 2))
    fn(n, *[a.ctypes.data for a in buffers], out.ctypes.data)
    if not np.isfinite(out).all():
        raise FloatingPointError("Invalid Gaussian score")
    return out


@torch.no_grad()
def features(obs, cfg):
    scale = json.loads((OUT / "latent_coherence.json").read_text())[
        "inverse_temperatures"
    ]["joint"]
    parts = []
    for lo in range(0, len(obs[0]), 32):
        batch, _ = lc.inputs(mb.subset(obs, slice(lo, lo + 32)))
        scores, law, _ = cfg["model"].scores(batch)
        logits = scores["joint"].double() * scale
        duration = lc.duration_probs(logits, law).numpy()[:, :, 1:]
        parts.append((logits.numpy(), duration / duration.sum(-1, keepdims=True)))
    original, duration = map(np.concatenate, zip(*parts))
    geom = ap.geometry(*obs[:4])
    delayed = (np.arange(N + 2) == N).astype(float)
    link = (np.arange(N + 2) < N).astype(float)
    design = np.stack(np.broadcast_arrays(geom, original - geom, link, delayed), -1)
    return design, duration


def calibrate(design, y):
    # Convex negative log likelihood of the entire exclusive cover.
    phi = torch.from_numpy(design)
    target = torch.as_tensor(y)

    def loss(a):
        params = torch.tensor(a, requires_grad=True)
        objective = ap.nll(phi @ params, target).mean()
        objective.backward()
        return objective.item(), params.grad.numpy()

    res = minimize(
        loss,
        [1.0, 1.0, 0.0, 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 3), (0, 3), (-3, 3), (-3, 3)],
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def draw_covers(logits, duration, count, rng):
    # Suffix partition recursion, then many conditional draws per scene.
    w, z = ap.partition(torch.as_tensor(logits), True)
    w = w.numpy()
    dest, free = [a.numpy() for a in ap.bits(N)]
    b = len(w)
    row = np.arange(b)[:, None]
    mask = np.zeros((b, count), int)
    y = np.empty((b, count, N), np.int32)
    for i in range(N):
        a = z[i + 1].numpy()
        p = w[:, i, None, :] * a[row, mask, None]
        p[:, :, :N] = w[:, i, None, :N] * free[mask] * a[row[..., None], dest[mask]]
        k = lc.categorical(p, rng).clip(max=N + 1)
        mask |= np.where(k < N, 1 << k, 0)
        d = (
            lc.categorical(
                np.broadcast_to(duration[:, i, None], (b, count, H)), rng
            ).clip(max=H - 1)
            + 1
        )
        y[:, :, i] = np.where(k < N, k, np.where(k == N, N + d, N))
    return y


def bank(fn, obs, cfg, design, duration, params, count, seed):
    args = mb.arrays(obs, cfg)
    logits = design @ params
    rng = np.random.default_rng(seed)
    y = draw_covers(logits, duration, count, rng)
    f = np.empty((len(y), count, 2))
    for i, options in enumerate(y):
        e = rng.standard_normal((count, N, H, 2))
        f[i] = field_scores(fn, args, i, options, e)
    return y, f


def scenes(m, j, n, seed):
    if j in (11, 12) and seed == 0:
        obs, truth = mb.replay(m, j)
        return mb.subset(obs, slice(n)), mb.subset(truth, slice(n))
    return lc.simulate(
        m,
        phase_pool(m),
        n,
        N,
        "switch",
        np.random.default_rng(seed),
        (64, 96) if j == 10 else (0, 96),
    )


def generate(fn, cfg, m, j, n, count, seed, params=None):
    obs, truth = scenes(m, j, n, seed)
    x, dur = features(obs, cfg)
    if params is None:
        params = calibrate(x, truth[0])
    start = perf_counter()
    labels, scores = bank(fn, obs, cfg, x, dur, params, count, 899000 + j * 1000 + seed)
    print("bank", j, n, count, params, perf_counter() - start, flush=True)
    return dict(
        design=x,
        duration=dur,
        params=params,
        labels=labels,
        scores=scores,
        y=truth[0],
        d=truth[1],
        t=obs[2],
    )


def local(data, original=False):
    a = [1.0, 1.0, 0.0, 0.0] if original else data["params"]
    return ap.marginal(data["design"] @ a)


def categories(labels):
    return np.where(labels < N, labels, np.where(labels == N, N + 1, N))


def index_array(labels):
    b = len(labels)
    return categories(labels) + (N + 2) * np.arange(b * N).reshape(b, 1, N)


def aggregate(keys, w):
    b = len(w)
    weights = np.broadcast_to(w[..., None], keys.shape)
    return np.bincount(
        keys.ravel(), weights.ravel(), minlength=b * N * (N + 2)
    ).reshape(b, N, N + 2)


def statistics(labels, t, scores):
    # Number of weak emissions before the bright event or before exit.
    durations = np.concatenate(
        [t - 1, np.broadcast_to(np.arange(H + 1), (len(t), H + 1))], axis=1
    )
    count = durations[np.arange(len(t))[:, None, None], labels].sum(-1)
    return np.concatenate([scores, count[..., None]], axis=-1)


def weights(stat, beta):
    return softmax(stat @ np.asarray(beta), axis=1)


def fit_correction(data, mode):
    # Protect the analytic local law against finite-bank noise by mixing
    # whole distributions. Fit only to training-scene assignment Brier.
    baseline = local(data)
    truth = np.eye(N + 2)[data["y"]]
    keys = index_array(data["labels"])
    stat = statistics(data["labels"], data["t"], data["scores"])
    if mode == "length":
        cols = [2]
    elif mode == "isolated":
        cols = [1, 2]
    elif mode == "joint":
        cols = [0, 2]
    else:
        raise ValueError(mode)
    features = np.ascontiguousarray(stat[:, :, cols])

    def objective(a):
        w = weights(features, a[:-1])
        g = aggregate(keys, w) - baseline
        delta = baseline + a[-1] * g - truth
        # Derivative through self-normalized weights.
        d = delta.ravel()[keys].sum(-1)
        dw = w * (d - (w * d).sum(1, keepdims=True))
        grad = np.einsum("br,brk->k", dw, features) * a[-1]
        scale = 1.0 / (N * len(keys))
        return scale * (delta**2).sum(), 2 * scale * np.r_[grad, (delta * g).sum()]

    start = [-0.01, 0.6] if mode == "length" else [0.12, 0.0, 0.6]
    bounds = (
        [(-1.0, 1.0), (0.0, 1.0)]
        if mode == "length"
        else [(0.0, 1.0), (-1.0, 1.0), (0.0, 1.0)]
    )
    res = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1.0e-12, "gtol": 1.0e-8},
    )
    if not res.success:
        raise RuntimeError(res.message)
    beta = np.zeros(3)
    beta[cols] = res.x[:-1]
    return dict(beta=beta.tolist(), mix=res.x[-1], training_brier=res.fun)


def train(data):
    out = {m: fit_correction(data, m) for m in ["length", "isolated", "joint"]}
    out["params"] = data["params"].tolist()
    return out


def predict(data, fit):
    keys = index_array(data["labels"])
    stat = statistics(data["labels"], data["t"], data["scores"])
    w = weights(stat, fit["beta"])
    p = aggregate(keys, w)
    return local(data) * (1 - fit["mix"]) + p * fit["mix"], 1.0 / (w * w).sum(1)


def donors(q):
    """Estimate a normalized point response and chains within a single half."""
    from scipy.ndimage import maximum_filter
    from scipy.spatial.distance import cdist

    traces = []
    prev = np.empty((0, 2))
    ids = []
    for t, b in enumerate(abs(q)):
        p = np.argwhere((maximum_filter(b, 7) == b) & (b > 4))
        p = p[(p.min(1) > 10) & (p.max(1) < 189)]
        d = cdist(p, prev) <= 2
        nxt = []
        for i, pt in enumerate(p):
            match = np.flatnonzero(d[i])
            if len(match) == 1 and d[:, match[0]].sum() == 1:
                jj = ids[match[0]]
            else:
                jj = len(traces)
                traces.append([])
            traces[jj].append((t, *pt))
            nxt.append(jj)
        prev, ids = p, nxt
    chains = [np.array(s) for s in traces if len(s) >= 5]
    t, z, x = np.vstack(chains).T
    dz, dx = np.mgrid[-4:5, -4:5]
    crop = (
        q[t[:, None, None], z[:, None, None] + dz, x[:, None, None] + dx]
        / q[t, z, x, None, None]
    )
    psf = np.median(crop.real, 0) + 1j * np.median(crop.imag, 0)
    return dict(iq=q.astype("complex64"), psf=psf, chains=chains)


def split_data(root, j, cfg, n=512, repeat=False):
    movie = mb.tf.split_movie(np.load(root / f"iq{j}.npy"))
    prefix = donors(movie[:48])
    test = donors(movie[48:])
    psf = np.zeros_like(cfg["psf"])
    psf[:9, :9] = prefix["psf"]
    psf = np.roll(psf, (-4, -4), axis=(0, 1))
    spectrum = (abs(mb.tf.fft(mb.tf.tiles(movie[:48]))) ** 2).mean((0, 1)) + 0.1
    rng = np.random.default_rng((89600 if repeat else 89300) + j)
    obs, truth = lc.simulate(test, phase_pool(test), n, N, "switch", rng, (0, 48))

    def mismatch(template):
        return np.linalg.norm(template - test["psf"]) / np.linalg.norm(test["psf"])

    details = dict(
        chains_fit=len(prefix["chains"]),
        chains_test=len(test["chains"]),
        snippets=len(phase_pool(test)),
        fixed=mismatch(np.roll(cfg["psf"], (4, 4), axis=(0, 1))[:9, :9]),
        adapted=mismatch(prefix["psf"]),
    )
    settings = dict(
        fixed=cfg,
        psf=dict(cfg, psf=psf),
        spectrum=dict(cfg, spectrum=spectrum),
        both=dict(cfg, spectrum=spectrum, psf=psf),
    )
    return obs, truth, settings, details


def transfer(fn, root, j, cfg, params, repeat=False):
    obs, truth, settings, details = split_data(root, j, cfg, repeat=repeat)
    x, dur = features(obs, cfg)
    data = dict(design=x, duration=dur, params=params, y=truth[0], d=truth[1], t=obs[2])
    for name, setting in settings.items():
        if repeat and name != "both":
            continue
        labels, scores = bank(
            fn, obs, setting, x, dur, params, 1024, (8980 if repeat else 8910) + j
        )
        if "labels" in data:
            np.testing.assert_equal(labels, data["labels"])
        data["labels"] = labels
        data[name] = scores
        print(j, name, details, flush=True)
    return data, details


def known_response(fn, m, j, cfg, previous):
    """Diagnostic upper-information control using the injection kernel itself."""
    obs, _ = mb.replay(m, j)
    template = np.zeros_like(cfg["psf"])
    template[:9, :9] = m["psf"]
    oracle = dict(cfg, psf=np.roll(template, (-4, -4), axis=(0, 1)))
    labels, scores = bank(
        fn,
        obs,
        oracle,
        previous["design"],
        previous["duration"],
        previous["params"],
        1024,
        899000 + j * 1000,
    )
    np.testing.assert_equal(labels, previous["labels"])
    return scores


def paths(obs, y, e):
    x, v, t, r = obs[:4]
    b = np.arange(len(y))[:, None]
    j = y.clip(max=N - 1)
    d = np.where(y < N, t[b, j], y - N)
    walk = 0.48 * e.cumsum(2)
    last = walk[b, np.arange(N), d.clip(min=1) - 1]
    slope = np.where(
        (y < N)[..., None], (r[b, j] - x - last) / d.clip(min=1)[..., None], v
    )
    time = np.arange(1, H + 1)
    z = x[:, :, None] + slope[:, :, None] * time[:, None] + walk
    return np.where((time <= d[..., None])[..., None], z, np.nan)


def sample(fn, obs, cfg, fit, seed, count=1024):
    """Return one complete first-return draw per scene and the marginal ESS diagnostic."""
    x, dur = features(obs, cfg)
    logits = x @ fit["params"]
    rng = np.random.default_rng(seed)
    y = draw_covers(logits, dur, count, rng)
    args = mb.arrays(obs, cfg)
    chosen = []
    innovations = []
    ess = []
    for i, options in enumerate(y):
        e = rng.standard_normal((count, N, H, 2))
        scores = field_scores(fn, args, i, options, e)
        st = statistics(options[None], obs[2][i : i + 1], scores[None])
        w = weights(st, fit["joint"]["beta"])[0]
        k = rng.choice(count, p=w) if rng.random() < fit["joint"]["mix"] else 0
        chosen.append(options[k])
        innovations.append(e[k])
        ess.append(1.0 / (w @ w))
    chosen = np.stack(chosen)
    return chosen, paths(obs, chosen, np.stack(innovations)), np.array(ess)


def matched(p, y, boot, repeat=False):
    # Re-estimate the operating point within every bootstrap sample.
    link = y < N
    table = []
    grid = np.linspace(-0.4, 0.4, 81)
    if repeat:
        grid = np.r_[grid, np.linspace(0.41, 1.0, 60)]
    for penalty in grid[::-1]:
        gain = p.copy()
        gain[:, :, :N] -= penalty
        k = ap.decide(gain)
        table.append(
            np.stack([((k < N) & ~link).sum(1), ((k == y) & link).sum(1)], axis=-1)
        )
    curve = boot @ np.stack(table, axis=1).reshape(len(y), -1)
    curve = curve.reshape(len(boot), -1, 2)
    curve /= (boot @ np.stack([(~link).sum(1), link.sum(1)], axis=1))[:, None]
    values = []
    for f, r in zip(curve[:, :, 0], curve[:, :, 1]):
        if not (f[0] < 0.4 < f[-1]) or np.any(np.diff(f) < -1.0e-10):
            raise ValueError("Operating point not bracketed or non-monotone")
        if repeat and f[0] >= 0.1:
            raise ValueError("Check low false-link grid")
        values.append(
            [np.interp(0.4, f, r), np.interp(0.1, f, r)]
            if repeat
            else np.interp(0.4, f, r)
        )
    return np.asarray(values)


def paired_interval(diff):
    return [diff[0], *np.quantile(diff[1:], [0.025, 0.975])]


def evaluate(data, fit, split=False):
    """Per-scene paired evaluation. The operating point uses labels only here."""
    results = {}
    raw = {}
    y = data["y"]
    b = len(y)
    boot = np.vstack(
        [
            np.ones(b),
            np.random.default_rng(897).multinomial(b, np.full(b, 1.0 / b), 2000),
        ]
    )
    rates = {}

    def add(name, p, ess=None):
        z, raw[name] = cf.marginal_metrics(p, y)
        z["column_excess"] = float(max(0, p[:, :, :N].sum(1).max() - 1.0))
        # Sweep the link penalty before imposing the one-to-one assignment.
        rates[name] = matched(p, y, boot)
        z["at40"] = rates[name][0]
        if ess is not None:
            z["ess"] = np.quantile(ess, [0.1, 0.5, 0.9]).tolist()
        results[name] = z
        print(
            name,
            *[
                round(float(k), 5)
                for k in (
                    z["identity"],
                    z["false_link"],
                    z["brier"],
                    z["calibration"]["ece"],
                    z["at40"],
                )
            ],
            z.get("ess", ""),
            flush=True,
        )

    add("original", local(data, True))
    add("calibrated", local(data))
    if split:
        for name in ("fixed", "psf", "spectrum", "both"):
            d = dict(data, scores=data[name])
            add(name, *predict(d, fit["joint"]))
        add("both_isolated", *predict(d, fit["isolated"]))
        add("half", *predict(d, dict(fit["joint"], mix=0.5)))
        compare = ["both", "psf", "half"]
    else:
        for name in ("length", "isolated", "joint"):
            add(name, *predict(data, fit[name]))
        add("untempered", *predict(data, dict(beta=[1.0, 0.0, 0.0], mix=1.0)))
        add("known", *predict(dict(data, scores=data["known"]), fit["joint"]))
        add("half", *predict(data, dict(fit["joint"], mix=0.5)))
        compare = ["joint", "known", "half"]
    paired = {name: cf.paired(raw, name) for name in compare}
    for model, ref in paired.items():
        for name, val in ref.items():
            val["at40"] = paired_interval(rates[model] - rates[name])
    return dict(models=results, differences=paired)


def replicate(data, fit):
    # Fresh simulations and random banks on the same movies. This is a
    # repeatability check, not an independent biological replicate.
    d = dict(data, scores=data["both"])
    y = d["y"]
    b = len(y)
    boot = np.vstack(
        [
            np.ones(b),
            np.random.default_rng(899).multinomial(b, np.full(b, 1.0 / b), 2000),
        ]
    )
    isolated = dict(
        fit["joint"], beta=[0.0, fit["joint"]["beta"][0], fit["joint"]["beta"][2]]
    )
    rates = {}
    results = {}
    raw = {}
    for name, p in [
        ("calibrated", local(d)),
        ("isolated_same", predict(d, isolated)[0]),
        ("both", predict(d, fit["joint"])[0]),
        ("half", predict(d, dict(fit["joint"], mix=0.5))[0]),
    ]:
        z, raw[name] = cf.marginal_metrics(p, y)
        rates[name] = matched(p, y, boot, True)
        z["at40"], z["at10"] = rates[name][0]
        results[name] = z
        print(
            name, z["at40"], z["at10"], z["brier"], z["calibration"]["ece"], flush=True
        )
    paired = {name: cf.paired(raw, name) for name in ["both", "half"]}
    for name, refs in paired.items():
        for ref, val in refs.items():
            for i, key in enumerate(["at40", "at10"]):
                val[key] = paired_interval(rates[name][:, i] - rates[ref][:, i])
    return dict(models=results, differences=paired)


def report(fit, replay, split, repeat):
    result = dict(fit=fit, replay=replay, split=split, repeat=repeat)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "hybrid_bridge.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    figure(result)


def main(root):
    train_movie = measured(root, 10)
    cfg = mb.fit(train_movie)
    replay, split, repeat = {}, {}, {}
    with tempfile.TemporaryDirectory() as f:
        fn = compile_scores(f)
        fit = train(generate(fn, cfg, train_movie, 10, 384, 1024, 8910))
        for j in [11, 12]:
            m = measured(root, j)
            d = generate(fn, cfg, m, j, 512, 1024, 0, fit["params"])
            d["known"] = known_response(fn, m, j, cfg, d)
            replay[str(j)] = evaluate(d, fit)
            fresh, details = transfer(fn, root, j, cfg, fit["params"])
            split[str(j)] = dict(evaluate(fresh, fit, True), response=details)
            rerun, _ = transfer(fn, root, j, cfg, fit["params"], True)
            repeat[str(j)] = replicate(rerun, fit)
    report(fit, replay, split, repeat)


def figure(data):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.labelcolor": "#293d53",
            "text.color": "#192d40",
            "axes.edgecolor": "#a5b3be",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(12.8, 4.0), layout="constrained", sharey=True
    )
    cases = [
        ("replay", "joint", "Replay, fixed"),
        ("replay", "known", "Replay, known PSF"),
        ("split", "both", "Adapted"),
        ("split", "half", "Adapted, 50%"),
        ("repeat", "both", "Repeat"),
        ("repeat", "half", "Repeat, 50%"),
    ]
    for ax, k, title, lab, scale in zip(
        axes,
        ["at40", "brier", "ece"],
        [
            "A   Identity recovery",
            "B   Association Brier score",
            "C   Calibration error",
        ],
        [
            "Change (percentage points)",
            "Change in Brier score",
            "Change in ECE (points)",
        ],
        [100, 1, 100],
    ):
        ax.set_title(title, fontsize=11.6, pad=14, fontweight="bold", loc="left")
        ax.set_xlabel(lab, labelpad=7)
        ax.axvline(0, color="#485663", lw=1, ls="--")
        ax.axhspan(1.5, 3.5, color="#eef3f8", zorder=-1)
        ax.set_yticks(range(6), [a[-1] for a in cases])
        ax.set_ylim(5.6, -0.6)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", lw=0.6, color="#d8e0e6")
        for i, j in enumerate(["11", "12"]):
            color = ["#23446a", "#b85114"][i]
            for row, (test, name, _) in enumerate(cases):
                r = data[test][j]
                if k == "ece":
                    change = lambda a: r["models"][a]["calibration"]["ece"]
                    mid = scale * (change(name) - change("calibrated"))
                    interval = None
                else:
                    mid, lo, hi = scale * np.asarray(
                        r["differences"][name]["calibrated"][k]
                    )
                    interval = [[mid - lo], [hi - mid]]
                ax.errorbar(
                    mid,
                    row + 0.14 * (2 * i - 1),
                    xerr=interval,
                    fmt=["o", "s"][i],
                    capsize=3,
                    ms=5.8,
                    color=color,
                    lw=1.5,
                    label="Mouse " + j if row == 0 else None,
                )
    axes[2].legend(
        loc="lower right",
        frameon=False,
        fontsize=10,
        ncol=1,
        handletextpad=0.1,
        borderaxespad=0.15,
    )
    fig.savefig(OUT / "hybrid_bridge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
