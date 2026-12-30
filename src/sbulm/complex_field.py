"""Joint complex field generation and collapsed posterior inference."""

from pathlib import Path
import tempfile
import subprocess
import ctypes
import sys
import json

import numpy as np
from . import latent_coherence as lc
from .latent_coherence import ap, H, S, OUT, measured, phase_pool, torch

L = 25


def compile_field(folder):
    lib = Path(folder) / "field.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).run_field
    fn.restype = None
    fn.argtypes = (
        [ctypes.c_int] * 8
        + [ctypes.c_void_p] * 10
        + [ctypes.c_double]
        + [ctypes.c_void_p] * 6
    )
    return fn


def fit(m):
    """Estimate a stationary complex background and a phase reference on mouse 10."""
    tiles = (
        m["iq"][:64].reshape(-1, 8, L, 8, L).transpose(0, 1, 3, 2, 4).reshape(-1, L, L)
    )
    spectrum = np.mean(abs(np.fft.fft2(tiles)) ** 2, axis=0) / L**2
    psf = np.zeros((L, L), complex)
    psf[:9, :9] = m["psf"]
    psf = np.roll(psf, (-4, -4), axis=(0, 1))
    ph = phase_pool(m)
    rho = np.exp(1j * (ph[:, 4:] - ph[:, 3:4])).mean(0)
    # Match the first two moments of uniform amplitudes in [.6,2] and [4,6].
    mu = rho[:, None] * [1.3, 5.0]
    a2 = np.array([1.3**2 + 1.4**2 / 12, 25 + 4 / 12])
    var = np.stack([a2 + np.zeros_like(mu.real), a2 - abs(mu) ** 2], -1).reshape(H, 4)
    data = json.loads((OUT / "latent_coherence.json").read_text())
    model = lc.Joint()
    model.load_state_dict({k: lc.tensor(v) for k, v in data["weights"].items()})
    train = m["iq"][:64].astype(complex)
    interp = (train[:-2] + train[2:]) * 0.5
    alpha = np.vdot(interp, train[1:-1]) / np.vdot(interp, interp)
    return dict(
        alpha=alpha,
        spectrum=spectrum + 0.1,
        psf=psf,
        mu=mu,
        var=var,
        model=model.eval(),
        T=np.array(data["transition"]),
        hazard=data["hazard"],
    )


def atom(psf, loc):
    """Periodic bilinear translate of a PSF with its peak at index (0,0)."""
    z, x = np.array(loc) + L // 2
    i, j = int(np.floor(z)), int(np.floor(x))
    u, v = z - i, x - j
    return sum(
        a * b * np.roll(psf, (i + k, j + l), axis=(0, 1))
        for k, a in enumerate((1 - u, u))
        for l, b in enumerate((1 - v, v))
    )


def render(psf, positions, coeff):
    """Coherent sum over complex source coefficients before adding any noise."""
    pos = np.asarray(positions)
    field = np.zeros((*pos.shape[:-2], L, L), complex)
    for index in np.ndindex(*pos.shape[:-1]):
        if coeff[index] != 0:
            field[index[:-1]] += coeff[index] * atom(psf, pos[index])
    return field


def log_density(data, mean, spectrum):
    """Proper circular complex Gaussian with spatially circulant covariance."""
    return -(
        abs(np.fft.fft2(data - mean)) ** 2 / (L * L * spectrum)
        + np.log(np.pi * spectrum)
    ).sum(axis=(-2, -1))


def filters(data, psf, spectrum):
    h = np.fft.fft2(psf)
    return (
        np.fft.ifft2(np.conj(h) * np.fft.fft2(data) / spectrum),
        np.fft.ifft2(abs(h) ** 2 / spectrum),
    )


def infer(
    fn,
    obs,
    cfg,
    seed=421,
    k=4,
    burn=5,
    keep=14,
    chains=2,
    mask=-1,
    independent=False,
    noise=1.0,
):
    x, v, t, r, prefix, field = obs
    b, n = t.shape
    if not (
        cfg["psf"].shape == (L, L)
        and cfg["spectrum"].shape == (L, L)
        and cfg["mu"].shape == (H, 2)
        and cfg["var"].shape == (H, 4)
        and cfg["T"].shape == (2, 2)
        and 0 < cfg["hazard"] < 1
        and noise > 0
    ):
        raise ValueError("Invalid field parameters")
    if not (
        n >= 1
        and r.shape == x.shape == v.shape == (b, n, 2)
        and field.shape == (b, H, L, L)
        and prefix.shape == (b, n, 4)
        and np.all((t >= 2) & (t <= H) & (t == np.floor(t)))
        and -1 <= mask < H
        and chains > 0
        and keep > 0
        and burn >= 0
    ):
        raise ValueError("Invalid observations or sampler settings")
    _, paths = lc.probes(obs, k)
    K = paths.shape[3]
    matched, ker = filters(field, cfg["psf"], cfg["spectrum"] * noise)
    mean = prefix[:, :, 3, None, None] * cfg["mu"]
    prior = ap.geometry(x, v, t, r)
    with torch.no_grad():
        init = (
            cfg["model"]
            .initial(lc.tensor(ap.history(prefix)))
            .sigmoid()
            .numpy()
            .clip(0.001, 0.999)
        )
    out = [
        np.zeros(shape)
        for shape in [
            (b, n, n + 2),
            (b, n, H),
            (b, n, H),
            (b, n, n + 1, K, H),
            (b, chains, n, n + 2),
        ]
    ]
    out.append(np.zeros((b, 2, L, L), complex))
    for i in range(b):
        arrays = [
            np.ascontiguousarray(a, dtype=d)
            for a, d in zip(
                [
                    t[i],
                    r[i],
                    paths[i],
                    matched[i],
                    ker,
                    mean[i],
                    cfg["var"],
                    prior[i],
                    init[i],
                    cfg["T"],
                ],
                [
                    np.int32,
                    float,
                    float,
                    complex,
                    complex,
                    complex,
                    float,
                    float,
                    float,
                    float,
                ],
            )
        ]
        if not all(np.isfinite(a).all() for a in arrays) or np.max(abs(paths[i])) > 1e6:
            raise ValueError(
                "Nonfinite data or coordinates outside the supported range"
            )
        fn(
            n,
            K,
            burn,
            keep,
            chains,
            seed + i,
            mask,
            int(independent),
            *[a.ctypes.data for a in arrays],
            cfg["hazard"],
            *[a[i].ctypes.data for a in out],
        )
    p, alive, coh, held, trace, recon = out
    result = dict(p=p, alive=alive, coh=coh, trace=trace)
    if mask >= 0:
        pred = np.zeros_like(field[:, mask], dtype=complex)
        for i, j, u, l in np.argwhere(held[..., mask] > 0):
            end = u < n and t[i, u] == mask + 1
            pred[i] += (
                held[i, j, u, l, mask]
                * mean[i, j, mask, int(end)]
                * atom(cfg["psf"], paths[i, j, u, l, mask])
            )
        result["prediction"] = pred
        if not independent and 0 < mask < H - 1:
            background = field[:, [mask - 1, mask + 1]] - np.fft.ifft2(
                np.fft.fft2(recon) * np.fft.fft2(cfg["psf"])
            )
            result["residual_prediction"] = pred + cfg["alpha"] * background.mean(1)
    return result


def chunks(fn, obs, cfg, seed=421, **kw):
    result = []
    for i in range(0, len(obs[0]), 32):
        result.append(infer(fn, tuple(a[i : i + 32] for a in obs), cfg, seed + i, **kw))
    return {k: np.concatenate([z[k] for z in result]) for k in result[0]}


def marginal_metrics(p, y):
    # For the empirical marginals, extrapolate neither missing states nor zero probabilities.
    b, n = y.shape
    link = y < n
    pick = ap.decide(p)
    correct = pick == y
    confidence = np.take_along_axis(p, pick[..., None], -1)[..., 0]
    brier = ((p - np.eye(n + 2)[y]) ** 2).sum(-1)
    raw = np.column_stack(
        [
            (correct & link).sum(1),
            link.sum(1),
            brier.mean(1),
            ((pick < n) & ~link).sum(1),
            (~link).sum(1),
        ]
    )
    return (
        dict(
            identity=correct[link].mean(),
            false_link=(pick[~link] < n).mean(),
            brier=brier.mean(),
            calibration=ap.reliability(confidence, correct),
            all_sources=correct.mean(),
            exact=correct.all(1).mean(),
            initial_presence=ap.reliability(1 - p[:, :, -1], y != n + 1),
        ),
        raw,
    )


def audit(res, truth):
    y, d, c, x = truth
    active = S <= d[..., None]
    p = res["p"]
    a = res["alive"]
    z = res["coh"]
    # Sampled joint probability of activity and coherence.
    trace = res["trace"]
    cv = np.abs(trace[:, 0] - trace[:, 1]).sum(-1) / 2
    return dict(
        chain_tv=cv.mean(),
        column_excess=np.maximum(0, p[:, :, : y.shape[1]].sum(1) - 1).max(),
        active=ap.reliability(a, active),
        joint_active_coherent=ap.reliability(z, active & c),
    )


def calibrate(fn, cfg, m):
    obs, truth = lc.simulate(
        m, phase_pool(m), 192, 5, "switch", np.random.default_rng(86401), (64, 96)
    )
    stats = {}
    for scale in [0.4, 0.7, 1.0, 1.5, 2.25]:
        res = chunks(fn, obs, cfg, seed=860, noise=scale, burn=10, keep=30)
        st, _ = marginal_metrics(res["p"], truth[0])
        stats[scale] = st["brier"]
    return min(stats, key=stats.get), stats


def paired(raw, key="field"):
    boot = np.random.default_rng(867).integers(
        len(raw[key]), size=(2000, len(raw[key]))
    )
    intervals = {}
    for name, value in raw.items():
        if name == key:
            continue
        row = {}
        for tag, j in [("identity", 0), ("brier", 2), ("false_link", 3)]:
            d = raw[key][:, j] - value[:, j]
            n = np.ones(len(d)) if j == 2 else value[:, j + 1]
            row[tag] = [
                d.sum() / n.sum(),
                *np.quantile(d[boot].sum(1) / n[boot].sum(1), [0.025, 0.975]),
            ]
        intervals[name] = row
    return intervals


def baselines(obs, cfg):
    scale = json.loads((OUT / "latent_coherence.json").read_text())[
        "inverse_temperatures"
    ]
    out = {k: [] for k in ["joint", "pooled"]}
    for i in range(0, len(obs[0]), 64):
        batch, _ = lc.inputs(tuple(a[i : i + 64] for a in obs))
        with torch.no_grad():
            s = cfg["model"].scores(batch)[0]
        for k in out:
            out[k].append(ap.marginal(s[k].double() * scale[k]))
    return {k: np.concatenate(v) for k, v in out.items()}


def compare(fn, cfg, m, j, scale):
    seed = j * 10000 + 851
    obs, truth = lc.simulate(
        m, phase_pool(m), 512, 8, "switch", np.random.default_rng(seed)
    )
    y = truth[0]
    metrics = {}
    raw = {}
    for name, p in baselines(obs, cfg).items():
        metrics[name], raw[name] = marginal_metrics(p, y)
    for name, opts in [("isolated", dict(independent=True)), ("field", {})]:
        res = chunks(
            fn, obs, cfg, seed=86000 + j * 1000, noise=scale, burn=15, keep=60, **opts
        )
        metrics[name], raw[name] = marginal_metrics(res["p"], y)
        metrics[name].update(audit(res, truth))
        print(
            j,
            name,
            [
                (k, round(float(metrics[name][k]), 5))
                for k in ["identity", "false_link", "brier", "chain_tv"]
            ],
            flush=True,
        )
    metrics["field_minus"] = paired(raw)
    metrics["returns"] = int((y < 8).sum())
    return metrics


def held_error(target, pred):
    energy = (abs(target) ** 2).sum((1, 2), dtype=float)
    squared = (abs(target - pred) ** 2).sum((1, 2), dtype=float)
    return dict(
        relative_mse=squared.sum() / energy.sum(),
        energy=energy.sum(),
        sse=squared.sum(),
    )


def check_hidden(fn, cfg, m, j, scale):
    # Candidate positions and event times remain available, including at the
    # masked frame. Only its IQ values are withheld from the likelihood.
    seed = j * 10000 + 851
    pool = phase_pool(m)
    obs, truth = lc.simulate(m, pool, 512, 8, "switch", np.random.default_rng(seed))
    blank = dict(m, iq=np.zeros_like(m["iq"]))
    signal = lc.simulate(blank, pool, 512, 8, "switch", np.random.default_rng(seed))[0][
        -1
    ]
    obs = tuple(a[:192] for a in obs)
    target = obs[-1][:, 2].copy()
    obs[-1][:, 2] = 0
    region = (slice(None), slice(6, 19), slice(6, 19))

    def scores(z):
        return dict(
            measured_plus_injection=held_error(target[region], z[region]),
            injection_only=held_error(signal[:192, 2][region], z[region]),
        )

    result = dict(interpolation=scores((obs[-1][:, 1] + obs[-1][:, 3]) * 0.5))
    for mode in [True, False]:
        result0 = chunks(
            fn,
            obs,
            cfg,
            seed=4210 + j * 1000,
            noise=scale,
            burn=10,
            keep=30,
            mask=2,
            independent=mode,
        )
        pred = result0["prediction"]
        if not mode:
            result["residual"] = scores(result0["residual_prediction"])
        result["isolated" if mode else "field"] = scores(pred)
    return result


def native(fn, cfg, m, scale):
    """Predict missing native IQ from two or more nearby envelope tracklets.
    Only the bright events at frame four and prefix information are supplied.
    """
    iq = m["iq"]
    out = []
    for frame in range(3, len(iq) - H):
        tracks = [
            a[frame - a[0, 0] - 3 : frame - a[0, 0] + 5]
            for a in m["chains"]
            if a[0, 0] <= frame - 3 and a[-1, 0] >= frame + 4
        ]
        used = set()
        for a in tracks:
            z, x = a[3, 1:]
            if min(z, x) < 12 or max(z, x) > 187:
                continue
            ids = tuple(
                i for i, b in enumerate(tracks) if abs(b[:, 1:] - [z, x]).max() <= 10
            )
            if len(ids) < 2 or ids in used:
                continue
            used.add(ids)
            q = np.stack([tracks[i] for i in ids])
            prefix = iq[tuple(q[:, :4].transpose(2, 0, 1))]
            field = iq[
                frame + 1 : frame + 1 + H, z - 12 : z + 13, x - 12 : x + 13
            ].copy()
            target = field[1].copy()
            field[1] = 0
            raw = (
                q[:, 3, 1:] - [z, x],
                (q[:, 3, 1:] - q[:, 0, 1:]) / 3,
                np.full(len(q), 4),
                q[:, -1, 1:] - [z, x],
                prefix / abs(prefix),
                field,
            )
            obs = tuple(b[None] for b in raw)
            fit0 = infer(
                fn, obs, cfg, seed=frame, noise=scale, burn=15, keep=60, mask=1
            )
            pred = fit0["prediction"][0]
            out.append(
                (
                    target,
                    pred,
                    (field[0] + field[2]) * 0.5,
                    fit0["residual_prediction"][0],
                )
            )
    z, p, r, adjusted = np.stack(out).transpose(1, 0, 2, 3)[:, :, 4:21, 4:21]
    return dict(
        n=len(out),
        field=held_error(z, p),
        residual=held_error(z, adjusted),
        interpolation=held_error(z, r),
    )


def n8_audit(fn, cfg, m):
    """Exploratory recalibration at the target count, on movie 10 only."""
    obs, truth = lc.simulate(
        m, phase_pool(m), 128, 8, "switch", np.random.default_rng(86402), (64, 96)
    )
    stats = {}
    for mode in [True, False]:
        grid = {}
        for scale in [0.7, 1.0, 1.5, 2.25, 3.5, 5.0]:
            res = chunks(
                fn, obs, cfg, seed=861, noise=scale, burn=5, keep=15, independent=mode
            )
            st, _ = marginal_metrics(res["p"], truth[0])
            grid[scale] = st["brier"]
        stats["isolated" if mode else "field"] = dict(
            scale=min(grid, key=grid.get), grid=grid
        )
    return stats


def audit_scale(fn, cfg, m, j, setting, base):
    seed = j * 10000 + 851
    obs, truth = lc.simulate(
        m, phase_pool(m), 512, 8, "switch", np.random.default_rng(seed)
    )
    metrics = {}
    for name in ["isolated", "field"]:
        scale = setting[name]["scale"]
        if scale == base:
            continue
        res = chunks(
            fn,
            obs,
            cfg,
            seed=86000 + j * 1000,
            noise=scale,
            burn=15,
            keep=60,
            independent=name == "isolated",
        )
        st, _ = marginal_metrics(res["p"], truth[0])
        st.update(audit(res, truth))
        metrics[name] = st
    return metrics


def pair_study(cfg, m, scale, seed):
    """Known complex amplitudes. Can a pair be distinguished from absence?"""
    rng = np.random.default_rng(seed)
    t, z, x = rng.integers([0, 13, 13], [96, 187, 187], size=(2048, 3)).T
    noise = m["iq"][
        t[:, None, None],
        z[:, None, None] + np.arange(-12, 13)[:, None],
        x[:, None, None] + np.arange(-12, 13),
    ]
    spec = cfg["spectrum"] * scale
    matched, ker = filters(noise, cfg["psf"], spec)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, len(t)))
    y = np.tile(np.arange(4), len(t) // 4)
    out = {}
    for sep in (0, 1, 2, 4):
        # The same measured background and global phase for the two controls.
        x1, x2 = 12 - sep // 2, 12 - sep // 2 + sep
        z1, z2 = matched[:, 12, x1], matched[:, 12, x2]
        psf = np.zeros((L, L), complex)
        psf[:9, :9] = m["psf"]
        psf = np.roll(psf, (-4, -4), axis=(0, 1))
        a, b = atom(psf, [0, x1 - 12]), atom(psf, [0, x2 - 12])
        for sign in [1, -1]:
            amp = 1.3 * phase
            injected = amp[:, None, None] * (
                (y % 2)[:, None, None] * a + sign * (y // 2)[:, None, None] * b
            )
            corr = filters(injected, cfg["psf"], spec)[0]
            s1 = (
                2 * (amp.conj() * (z1 + corr[:, 12, x1])).real - 1.3**2 * ker[0, 0].real
            )
            s2 = (
                2 * sign * (amp.conj() * (z2 + corr[:, 12, x2])).real
                - 1.3**2 * ker[0, 0].real
            )
            cross = 2 * sign * 1.3**2 * ker[0, sep].real
            stats = {}
            for name, change in [("coherent", cross), ("omit_cross", 0)]:
                both = s1 + s2 - change
                if sep == 0 and sign == -1 and name == "coherent":
                    both = np.zeros_like(s1)  # exact null
                logits = np.stack([0 * s1, s1, s2, both], axis=-1)
                prob = np.exp(logits - logits.max(1, keepdims=True))
                prob /= prob.sum(1, keepdims=True)
                stats[name] = dict(
                    brier=((prob - np.eye(4)[y]) ** 2).sum(1).mean(),
                    correct=(prob.argmax(1) == y).mean(),
                    both_mass=prob[y == 3, 3].mean(),
                    absent_mass=prob[y == 0, 0].mean(),
                    both_vs_empty_auc=float(
                        (ap.rankdata(logits[y % 3 == 0, 3])[1::2].mean() - 256.5) / 512
                    ),
                )
            stats["power_ratio"] = float(
                np.sum(abs(a + sign * b) ** 2)
                / (np.sum(abs(a) ** 2) + np.sum(abs(b) ** 2))
            )
            out[f"{sep}_{sign}"] = stats
    return out


def operating_point(p, y):
    # Retract low-confidence links from the exclusive decision.
    pick = ap.decide(p)
    n = y.shape[1]
    sel = pick < n
    score = np.take_along_axis(p, pick[..., None], -1)[..., 0]
    idx = np.argsort(-score[sel])
    fp = np.cumsum((y[sel] >= n)[idx]) / (y >= n).sum()
    tp = np.cumsum((pick[sel] == y[sel])[idx]) / (y < n).sum()
    return fp, tp


def sensitivity(fn, cfg, m, j, scale):
    obs, truth = lc.simulate(
        m, phase_pool(m), 512, 8, "switch", np.random.default_rng(j * 10000 + 851)
    )
    y = truth[0]
    res = chunks(fn, obs, cfg, seed=86000 + j * 1000, noise=scale, burn=15, keep=60)
    p = res["p"]
    target = (ap.decide(p)[y >= 8] < 8).mean()
    out = {}
    for name, q in dict(field=p, **baselines(obs, cfg)).items():
        fp, tp = operating_point(q, y)
        out[name] = dict(
            at_10pct=np.interp(0.10, fp, tp), at_field_rate=np.interp(target, fp, tp)
        )
    long = chunks(
        fn,
        tuple(a[:32] for a in obs),
        cfg,
        seed=86000 + j * 1000,
        noise=scale,
        burn=60,
        keep=240,
    )
    out["longer"] = audit(long, tuple(a[:32] for a in truth))
    out["longer"]["tv_to_main"] = 0.5 * abs(long["p"] - p[:32]).sum(-1).mean()
    return out


def generate(cfg, positions, anchor, coherent, bright, rng, noise=1.0):
    """Sample from the conditional observation model for one movie.

    positions: (6, count, 2), relative pixel coordinates, NaN when inactive.
    anchor: (count,) complex unit phasors. coherent and bright: (6, count)
    boolean masks. A new arrival is bright and incoherent at its event.
    """
    t = np.arange(H)[:, None]
    alive = np.isfinite(positions).all(-1)
    mu = cfg["mu"][t, bright.astype(int)] * anchor * coherent
    variance = cfg["var"][t, 2 * bright.astype(int) + coherent.astype(int)]

    def normal(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)

    amplitudes = np.where(alive, mu + np.sqrt(variance) * normal(alive.shape), 0.0)
    field = render(cfg["psf"], positions, amplitudes)
    bg = np.fft.ifft2(normal(field.shape) * np.sqrt(cfg["spectrum"] * noise) * L)
    return field + bg, amplitudes


def figure(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.8))
    groups = list(data["test"].values())
    colors = ["#42607a", "#05796f", "#bc5422"]
    for i, (name, label) in enumerate(
        [("isolated", "Isolated"), ("field", "Shared field"), ("joint", "Local bridge")]
    ):
        a.bar(
            np.arange(2) + 0.24 * (i - 1),
            [np.mean([g[name][k] for g in groups]) for k in ["identity", "false_link"]],
            width=0.22,
            label=label,
            color=colors[i],
        )
    a.set_xticks([0, 1], ["Correct link ↑", "False link ↓"])
    a.set_ylim(0, 0.68)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    sep = [0, 1, 2, 4]
    for i, (name, label) in enumerate(
        [("omit_cross", "No cross term"), ("coherent", "Coherent")]
    ):
        b.plot(
            sep,
            [
                np.mean([g["pair"][f"{s}_-1"][name]["brier"] for g in groups])
                for s in sep
            ],
            lw=2,
            marker="o",
            label=label,
            color=colors[i],
        )
    b.set_xticks(sep)
    b.set_xlabel("Lateral separation (pixels)")
    b.set_ylabel("Four-state Brier score ↓")
    b.set_ylim(0.4, 0.75)
    for i, (name, label) in enumerate(
        [
            ("field", "Field"),
            ("residual", "+ residual"),
            ("interpolation", "Interpolation"),
        ]
    ):
        c.bar(
            np.arange(2) + 0.24 * (i - 1),
            [g["native"][name]["relative_mse"] for g in groups],
            width=0.22,
            label=label,
            color=colors[[1, 0, 2][i]],
        )
    c.set_xticks([0, 1], ["Mouse 11", "Mouse 12"])
    c.set_ylabel("Normalized squared error ↓")
    c.set_ylim(0, 1.08)
    for ax, title in zip(
        (a, b, c),
        [
            "A   Eight injected sources",
            "B   Opposite phases",
            "C   Masked native IQ frame",
        ],
    ):
        ax.set_title(
            title, loc="left", fontsize=11, fontweight="bold", pad=12, color="#173455"
        )
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.24),
            ncol=3,
            fontsize=8,
            frameon=False,
            handlelength=1.3,
            columnspacing=1.0,
        )
    fig.subplots_adjust(left=0.055, bottom=0.29, top=0.88, right=0.99, wspace=0.35)
    fig.savefig(OUT / "complex_field.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def benchmark(root):
    torch.set_num_threads(1)
    m = measured(root, 10)
    cfg = fit(m)
    with tempfile.TemporaryDirectory() as f:
        fn = compile_field(f)
        scale, cal = calibrate(fn, cfg, m)
        setting = n8_audit(fn, cfg, m)
        data = dict(
            noise=scale,
            calibration=cal,
            setting=setting,
            alpha=[cfg["alpha"].real, cfg["alpha"].imag],
            test={},
        )
        for j in [11, 12]:
            m = measured(root, j)
            d = compare(fn, cfg, m, j, scale)
            d["native"] = native(fn, cfg, m, scale)
            d["hidden"] = check_hidden(fn, cfg, m, j, scale)
            d["n8"] = audit_scale(fn, cfg, m, j, setting, scale)
            d["pair"] = pair_study(cfg, m, scale, j * 1000 + 86)
            d["operating"] = sensitivity(fn, cfg, m, j, scale)
            data["test"][str(j)] = d
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "complex_field.json").write_text(json.dumps(data, allow_nan=False))
    figure(data)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
