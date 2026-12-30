"""Eight continuous trajectories with variable first returns and informed MH moves."""

import ctypes
import json
import sys
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.special import expit
import torch
from torch import nn
from . import temporal_field as tf
from . import complex_field as cf
from . import latent_coherence as lc
from .latent_coherence import ap, H, OUT, measured, phase_pool

N = 8
D = N + H + 1


def compile_sampler(folder):
    lib = Path(folder) / "moving.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fno-math-errno",
            "-fno-strict-aliasing",
            "-fPIC",
            "-shared",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).run_moving
    fn.restype = ctypes.c_double
    fn.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 18
    return fn


def fit(m):
    cfg = cf.fit(m)
    theta = tf.fit_amplitude(m)["motion"]
    # Attenuate memory by the previous fitted probability of retaining coherence.
    cfg["theta"] = np.r_[expit(theta[0]), theta[1:], cfg["T"][1, 1]]
    return cfg


def option_prior(x, v, t, r, hazard):
    base = ap.geometry(x, v, t, r)
    d = np.arange(1, H + 1)
    delay = (d - 1) * np.log1p(-hazard) + np.where(d == H, 0.0, np.log(hazard))
    return np.concatenate(
        [base[:, :, :N], base[:, :, N + 1 :], base[:, :, N : N + 1] + delay], 2
    )


def arrays(obs, cfg, cache=None):
    x, v, t, r, ref, field = obs
    if cache is None:
        C = cfg["spectrum"][:, :, None, None] * np.eye(H)
        cache = tf.prepare(field, cfg["psf"], C, "demeaned")
    matched, gram = cache
    with torch.no_grad():
        trust = cfg["model"].initial(lc.tensor(ap.history(ref))).sigmoid().numpy()
    prior = option_prior(x, v, t, r, cfg["hazard"])
    return x, v, r, t, cfg["theta"], trust, ref[:, :, -1], matched, gram, prior


def run(fn, args, burn, keep, seed, proposal=None, inspect=None, moments=False):
    """Call the numerical kernel, returning coherent samples and empirical marginals."""
    b = len(args[0])
    q, mu = proposal if proposal is not None else (args[-1], np.zeros((b, N, D, 2 * H)))
    items = (*args, q, mu)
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
        (N, D),
        (N, D),
        (N, D, 2 * H),
    ]
    types = [
        float,
        float,
        float,
        np.int32,
        float,
        float,
        complex,
        complex,
        complex,
        float,
        float,
        float,
    ]
    bufs = []
    for a, shape, dtype in zip(items, shapes, types):
        if a.shape not in [shape, (b, *shape)] or not np.isfinite(a).all():
            raise ValueError(
                f"Bad array {a.shape}, expected {shape} or a batch thereof"
            )
        bufs.append(np.broadcast_to(np.ascontiguousarray(a, dtype=dtype), (b, *shape)))
    if not (np.all((bufs[3] >= 2) & (bufs[3] <= H)) and burn >= 0 and keep > 0):
        raise ValueError("Invalid times or chain length")
    outputs = [
        np.zeros((b, N, D)),
        np.zeros((b, 7)),
        np.zeros((b, N), np.int32),
        np.full((b, N, H, 2), np.nan),
        np.zeros((b, N * (H + 1)), complex),
    ]
    if inspect is not None:
        outputs[2][:], outputs[3][:] = inspect
        if not ((outputs[2] >= 0) & (outputs[2] < D)).all():
            raise ValueError("Invalid state")
        keep = 0
    values = np.empty(b)
    sums = np.zeros((b, N, D, 2 * H)) if moments else None
    for i in range(b):
        values[i] = fn(
            burn,
            keep,
            seed + i,
            *[a[i].ctypes.data for a in bufs + outputs],
            sums[i].ctypes.data if moments else None,
        )
    if not np.isfinite(values).all():
        raise FloatingPointError("Invalid posterior precision")
    return (*outputs, values, sums) if moments else (*outputs, values)


def collapse(p):
    # The previous benchmark reports delayed/nonreturn and immediate exit separately.
    return np.concatenate(
        [p[:, :, :N], p[:, :, N + 1 :].sum(-1, keepdims=True), p[:, :, N : N + 1]], -1
    )


def stats(p, y, d, t):
    result, raw = cf.marginal_metrics(collapse(p), y)
    durations = np.column_stack([t, np.broadcast_to(np.arange(H + 1), (len(y), H + 1))])
    label = np.where(y < N, y, N + d)
    result["option_brier"] = ((p - np.eye(D)[label]) ** 2).sum(-1).mean()
    active = (p[..., None] * (durations[:, None, :, None] >= np.arange(1, H + 1))).sum(
        2
    )
    result["active_brier"] = (
        (active - (d[..., None] >= np.arange(1, H + 1))) ** 2
    ).mean()
    return result, raw


def chain_pair(fn, args, burn=8, keep=24, seed=8810, proposal=None):
    start = perf_counter()
    a = run(fn, args, burn, keep, seed, proposal)
    b = run(fn, args, burn, keep, seed + 10000, proposal)
    elapsed = perf_counter() - start
    counts = (a[1] + b[1]).sum(0)
    extra = dict(
        acceptance=(counts[1:6:2] / counts[:6:2]).tolist(),
        change=counts[-1] / counts[:6:2].sum(),
        ms=1000 * elapsed / len(a[0]),
        disagreement=0.5 * abs(a[0] - b[0]).sum(-1).mean(),
    )
    return 0.5 * (a[0] + b[0]), extra


def replay(m, j):
    return lc.simulate(
        m, phase_pool(m), 512, N, "switch", np.random.default_rng(j * 10000 + 851)
    )


def subset(obs, s):
    return tuple(a[s] for a in obs)


def first_stage(fn, cfg, m, j, burn=32, keep=96):
    obs, truth = replay(m, j)
    y, d = truth[:2]
    start = perf_counter()
    args = arrays(obs, cfg)
    prep = 1000 * (perf_counter() - start) / len(y)
    p, extra = chain_pair(fn, args, burn, keep, 88100 + j * 1000)
    extra["prepare_ms"] = prep
    result, raw = stats(p, y, d, obs[2])
    result.update(extra)
    compare = {"continuous": raw}
    for name, val in cf.baselines(obs, cfg).items():
        result[name], compare[name] = cf.marginal_metrics(val, y)
    result["differences"] = cf.paired(compare, "continuous")
    result["returns"] = int((y < N).sum())
    return result


def select_prior(fn, cfg, m):
    """Check prior and background assumptions on mouse 10 only."""
    obs, (y, d, *_) = lc.simulate(
        m, phase_pool(m), 96, N, "switch", np.random.default_rng(8826), (64, 96)
    )
    trials = []
    for mode in ["demeaned", "white"]:
        for scale in [0.5, 1.0, 2.0]:
            C = scale * cfg["spectrum"][:, :, None, None] * np.eye(H)
            cache = tf.prepare(obs[-1], cfg["psf"], C, mode)
            for persistence in [cfg["theta"][5], 1.0]:
                pars = dict(cfg, theta=np.r_[cfg["theta"][:5], persistence])
                args = arrays(obs, pars, cache)
                p, _ = chain_pair(fn, args, 12, 32)
                z, _ = stats(p, y, d, obs[2])
                trials.append(
                    dict(
                        mode=mode,
                        noise=scale,
                        persistence=persistence,
                        brier=z["brier"],
                        identity=z["identity"],
                        false_link=z["false_link"],
                    )
                )
    return trials


def selected(fn, cfg, m, j, best):
    obs, truth = replay(m, j)
    cfg = dict(cfg, theta=np.r_[cfg["theta"][:5], best["persistence"]])
    C = best["noise"] * cfg["spectrum"][:, :, None, None] * np.eye(H)
    cache = tf.prepare(obs[-1], cfg["psf"], C, best["mode"])
    args = arrays(obs, cfg, cache)
    p, extra = chain_pair(fn, args, 32, 96, 88100 + j * 1000)
    z, _ = stats(p, truth[0], truth[1], obs[2])
    z.update(extra)
    return z


def motion_features(prefix):
    """Previous six frames only. Estimate bulk apparent envelope motion
    by ridge-regularized Lucas-Kanade on each consecutive pair."""
    env = np.log1p(abs(prefix))
    grad = np.stack(np.gradient(0.5 * (env[:, :-1] + env[:, 1:]), axis=(-2, -1)), -1)
    A = grad[:, :, 1:-1, 1:-1].reshape(len(env), H - 1, -1, 2)
    b = -np.diff(env, axis=1)[:, :, 1:-1, 1:-1].reshape(len(env), H - 1, -1, 1)
    G = A.swapaxes(-1, -2) @ A
    u = np.linalg.solve(
        G
        + 0.02 * np.trace(G, axis1=-2, axis2=-1)[..., None, None] * np.eye(2)
        + 1e-6 * np.eye(2),
        A.swapaxes(-1, -2) @ b,
    )[..., 0]
    power = np.log(1.0e-8 + (abs(prefix) ** 2).mean((1, 2, 3)))
    return np.column_stack([power, u.mean(1), np.sqrt(np.mean(u**2, axis=1))])


def history_data(iq):
    # Seven calibration pairs and eight forward pairs per tile.
    blocks = tf.windows(iq)
    flat = lambda x: x.reshape(-1, H, 25, 25)
    return (
        flat(blocks[:, :7]),
        flat(blocks[:, 1:8]),
        flat(blocks[:, 7:-1]),
        flat(blocks[:, 8:]),
    )


def conditional_kernel(iq):
    past, future, test, _ = history_data(iq)
    x = motion_features(past)
    u = motion_features(test)
    scale = x.std(0).clip(min=1e-6)
    x = x / scale
    u = u / scale
    perm = np.random.default_rng(8827).permutation(len(u))
    shuffled = u.copy()
    shuffled[:, 1:] = shuffled[perm, 1:]

    def regress(feat, k):
        dist = ((feat[:, None, :k] - x[None, :, :k]) ** 2).sum(-1)
        bandwidth = np.partition(dist, 31, axis=1)[:, 31:32].clip(min=1e-6)
        weights = np.exp(-dist / bandwidth)
        return weights / weights.sum(1, keepdims=True)

    F = tf.fft(future)
    lags = np.stack(
        [(abs(F) ** 2).mean(1)]
        + [(F[:, k:] * F[:, :-k].conj()).sum(1) / H for k in range(1, H)],
        -1,
    )
    base = tf.covariances(iq[:48])["pooled"]
    # Each conditional estimate is a convex combination of PSD Toeplitz models.
    cond = dict(
        energy=regress(u, 1), motion=regress(u, 5), shuffled=regress(shuffled, 5)
    )
    return base, {
        name: (w @ lags.reshape(len(x), -1)).reshape(len(u), 25, 25, H)
        for name, w in cond.items()
    }


def cov_batch(base, model, idx):
    if model is None:
        return np.broadcast_to(base, (len(idx), *base.shape))
    dt = np.subtract.outer(np.arange(H), np.arange(H))
    a = model[idx][..., abs(dt)]
    return 0.5 * base + 0.5 * (np.where(dt >= 0, a, a.conj()) + 0.01 * np.eye(H))


def native_scores(iq, kernels):
    data = history_data(iq)[-1]
    base, pred = kernels
    result = {}
    for mode, seen, q in [
        ("missing", [0, 1, 3, 4, 5], [2]),
        ("future", [0, 1, 2, 3, 4], [5]),
    ]:
        z = data[:, q]
        truth = abs(z) ** 2
        total = truth.sum()
        d = {}
        for name, model in dict(pooled=None, **pred).items():
            err = []
            nll = []
            for idx in np.arange(len(data)).reshape(-1, 32):
                C = cov_batch(base, model, idx)
                obs = data[idx][:, None, seen]
                fit, var = tf.predict(C, obs, seen, q, True)
                diff = z[idx] - fit[:, 0]
                err.append((abs(diff) ** 2).sum((1, 2, 3)))
                noise = var.transpose(0, 3, 1, 2)
                nll.append(
                    (np.log(np.pi * noise) + abs(tf.fft(diff)) ** 2 / noise).mean()
                )
            e = np.concatenate(err)
            d[name] = dict(
                nmse=e.sum() / total,
                nll=np.mean(nll),
                tile_sse=e.reshape(64, 8).sum(1).tolist(),
            )
        result[mode] = d
    return result


def conditioned_cache(field, psf, C):
    P = tf.precision(C, "level")
    a = np.fft.fft2(psf)
    b = np.einsum("bxyij,bjxy->bixy", P, np.fft.fft2(field), optimize=True)
    return np.fft.ifft2(a.conj() * b), np.fft.ifft2(
        P.transpose(0, 3, 4, 1, 2) * abs(a) ** 2
    )


def test_injection(m, j, iq, b=128):
    # Replay the first b simulated events with a distinct native test tile
    # per scene. No synthetic source is present in the conditioning prefix.
    empty = dict(m, iq=np.zeros_like(m["iq"]))
    obs, truth = replay(empty, j)
    patches = history_data(iq)[-1]
    ids = np.random.default_rng(j + 8800).permutation(len(patches))[:b]
    obs = subset(obs, slice(b))
    obs[-1][:] += patches[ids]
    return obs, subset(truth, slice(b)), ids


def stage_two(fn, cfg, m, root, j):
    iq = tf.split_movie(np.load(root / f"iq{j}.npy"))
    kernels = conditional_kernel(iq)
    native = native_scores(iq, kernels)
    for k, z in native.items():
        print(
            j,
            k,
            {name: round(float(r["nmse"]), 6) for name, r in z.items()},
            flush=True,
        )
    base, pred = kernels
    obs, truth, ids = test_injection(m, j, iq)
    out = {}
    raw = {}
    for name in ["pooled", "energy", "motion", "shuffled"]:
        C = cov_batch(base, pred.get(name), ids)
        cache = conditioned_cache(obs[-1], cfg["psf"], C)
        args = arrays(obs, cfg, cache)
        p, extra = chain_pair(fn, args, 24, 72, 88600 + j * 1000)
        z, raw[name] = stats(p, truth[0], truth[1], obs[2])
        z.update(extra)
        out[name] = z
        print(j, name, z["identity"], z["brier"], flush=True)
    return dict(native=native, tracking=out, differences=cf.paired(raw, "motion"))


def teacher(fn, m, cfg):
    obs, _ = lc.simulate(
        m, phase_pool(m), 1024, N, "switch", np.random.default_rng(88888), (0, 64)
    )
    args = arrays(obs, cfg)
    t = run(fn, args, 48, 192, 884000, moments=True)
    return proposal_inputs(args), t[0], t[-1]


def proposal_inputs(args):
    """Sample the whitened matched field on each candidate line, in anchor phase."""
    x, v, r, t, theta, trust, anchor, field, _, prior = args
    b = len(x)
    dur = np.column_stack([t, np.broadcast_to(np.arange(H + 1), (b, H + 1))])
    slopes = np.concatenate(
        [
            (r[:, None] - x[:, :, None]) / t[:, None, :, None],
            np.broadcast_to(v[:, :, None], (b, N, H + 1, 2)),
        ],
        2,
    )
    loc = x[:, :, None, None] + slopes[:, :, :, None] * np.arange(1, H + 1)[:, None]
    iz, ix = (np.rint(loc).astype(int) + 12).transpose(4, 0, 1, 2, 3)

    def gather(i, j):
        return (
            field[
                np.arange(b)[:, None, None, None],
                np.arange(H),
                (iz + i) % 25,
                (ix + j) % 25,
            ]
            * anchor[:, :, None, None].conj()
        )

    z = gather(0, 0)
    active = np.broadcast_to(dur[:, None, :, None] >= np.arange(1, H + 1), z.shape)
    linked = np.broadcast_to(np.arange(D) < N, prior.shape)
    feats = [
        prior * 0.25,
        linked,
        np.broadcast_to(trust, prior.shape),
        np.broadcast_to(dur[:, None] / H, prior.shape),
        slopes[..., 0],
        slopes[..., 1],
        (slopes**2).sum(-1),
    ]
    seq = [active, np.log1p(abs(z)), np.arcsinh(z.real), np.arcsinh(z.imag)]
    for dz in [gather(1, 0) - gather(-1, 0), gather(0, 1) - gather(0, -1)]:
        seq.extend(
            [np.arcsinh(dz.real), np.arcsinh(dz.imag), np.arcsinh((dz * z.conj()).real)]
        )
    a = np.concatenate(
        [
            np.stack(feats, -1),
            (np.stack(seq, -1) * active[..., None]).reshape(b, N, D, -1),
        ],
        -1,
    )
    return a, prior, active.copy()


def network(width):
    return nn.Sequential(
        nn.Linear(width, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1 + 2 * H),
    )


def learned_move(net, a, prior, active):
    raw = net(a)
    q = prior + raw[..., 0].clamp(-5, 5)
    u = raw[..., 1:].reshape(*q.shape, H, 2).tanh()
    mask = active[..., None]
    avg = (u * mask).sum(-2, keepdim=True) / mask.sum(-2, keepdim=True).clamp(min=1)
    # A common increment in an endpoint-conditioned bridge cancels exactly.
    linked = (torch.arange(D) < N)[:, None, None]
    return q, ((u - avg * linked) * mask).flatten(-2)


def train(inputs, p, mu):
    torch.manual_seed(88123)
    a, prior, active, p, mu = map(torch.FloatTensor, (*inputs, p, mu))
    net = network(a.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    available = torch.ones_like(p)
    available[:, :, :N] = (1 - p[:, :, :N].sum(1, keepdim=True) + p[:, :, :N]).clamp(
        0.05, 1
    )
    for step in range(500):
        idx = torch.randint(len(p), (32,))
        q, shift = learned_move(net, a[idx], prior[idx], active[idx])
        # Approximate availability during fitting only. MH uses the exact free set.
        ce = -(p[idx] * (q + available[idx].log()).log_softmax(-1)).sum(-1)
        mse = (p[idx][..., None] * shift.square() - 2 * mu[idx] * shift).sum((-2, -1))
        loss = (ce + 0.25 * mse).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def proposal(net, args, mode):
    if mode == "prior":
        return None
    q, u = learned_move(net, *map(torch.FloatTensor, proposal_inputs(args)))
    if mode == "labels":
        u.zero_()
    return q.numpy(), u.numpy()


def diagnostics(fn, net, args, b=48):
    # Independent random streams for two approximate references.
    ref = [run(fn, args, 192, 960, k)[0] for k in (990000, 991000)]
    target = np.mean(ref, 0)
    out = {}
    out["reference_tv"] = 0.5 * abs(ref[0] - ref[1]).sum(-1).mean()
    methods = ["prior", "labels", "joint"]
    for name in methods:
        run(fn, args, 1, 1, 777, proposal(net, args, name))
        out[name] = []
    for length in (32, 64, 128):
        scores = {name: [] for name in methods}
        for rep in range(3):
            for i in range(3):
                name = methods[(i + rep) % 3]
                start = perf_counter()
                move = proposal(net, args, name)
                p, c, *_ = run(
                    fn, args, length // 4, length * 3 // 4, 920000 + rep * 1000, move
                )
                ms = (perf_counter() - start) * 1000 / b
                counts = c.sum(0)
                tv = 0.5 * abs(p - target).sum(-1).mean(-1)
                cross = ((p - ref[0]) * (p - ref[1])).sum(-1).mean()
                scores[name].append(
                    (
                        ms,
                        tv,
                        cross,
                        counts[1] / counts[0],
                        counts[-1] / counts[:6:2].sum(),
                    )
                )
        for name in methods:
            ms, tv, cross, acc, change = map(np.asarray, zip(*scores[name]))
            out[name].append(
                dict(
                    sweeps=length,
                    ms=np.median(ms),
                    times=ms.tolist(),
                    tv=tv.mean(),
                    per_scene=tv.mean(0).tolist(),
                    cross=cross.mean(),
                    acceptance=acc.mean(),
                    change=change.mean(),
                )
            )
    out["matched_ms"] = max(out[name][1]["ms"] for name in methods)
    for name in methods:
        times = [r["ms"] for r in out[name]]
        if not (times[0] < times[1] < times[2] and times[2] >= out["matched_ms"]):
            raise ValueError(times)
        out[name + "_tv"] = float(
            np.interp(out["matched_ms"], times, [r["tv"] for r in out[name]])
        )
    return out


def stage_three(fn, net, cfg, m, j, b=48):
    obs, _ = replay(m, j)
    args = arrays(subset(obs, slice(b)), cfg)
    return diagnostics(fn, net, args, b)


def tradeoff(p, y):
    # Descriptive operating curve only, not a threshold selected for deployment.
    positive = y < N
    table = []
    for penalty in np.linspace(-0.4, 0.4, 81):
        utility = p.copy()
        utility[:, :, :N] -= penalty
        k = ap.decide(utility)
        table.append(
            [penalty, (k[~positive] < N).mean(), (k[positive] == y[positive]).mean()]
        )
    a = np.asarray(table)[::-1]
    result, _ = cf.marginal_metrics(p, y)
    result["curve"] = table
    result["recovery_at_40"] = float(np.interp(0.4, a[:, 1], a[:, 2]))
    return result


def operating_check(fn, cfg, m, j, b=128):
    obs, truth = replay(m, j)
    obs = subset(obs, slice(b))
    args = arrays(obs, cfg)
    y = truth[0][:b]
    res = {"local": tradeoff(cf.baselines(obs, cfg)["joint"], y)}
    for name, burn, keep, seed in [
        ("short", 32, 96, 88100 + j * 1000),
        ("long", 192, 960, 816000),
    ]:
        p, extra = chain_pair(fn, args, burn, keep, seed)
        res[name] = {**tradeoff(collapse(p), y), **extra}
    return res


def summarize(proposals):
    for res in proposals.values():

        def at_time(method):
            series = res[method]
            times = [r["ms"] for r in series]
            return np.array(
                [
                    np.interp(res["matched_ms"], times, v)
                    for v in np.asarray([r["per_scene"] for r in series]).T
                ]
            )

        diff = at_time("joint") - at_time("prior")
        draws = np.random.default_rng(885).choice(diff, size=(4000, len(diff)))
        res["delta_tv"] = [diff.mean(), *np.quantile(draws.mean(1), [0.025, 0.975])]


def save(first, selection, selected_results, bg, proposals, weights, op):
    summarize(proposals)
    data = dict(
        eight=first,
        screen=selection,
        alternative=selected_results,
        background=bg,
        proposals=proposals,
        weights=weights,
        operating=op,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "moving_bridge.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    plot(data)


def main(root):
    m = measured(root, 10)
    cfg = fit(m)
    mice = {str(j): measured(root, j) for j in (11, 12)}
    with tempfile.TemporaryDirectory() as f:
        fn = compile_sampler(f)
        first = {j: first_stage(fn, cfg, z, int(j)) for j, z in mice.items()}
        screen = select_prior(fn, cfg, m)
        best = min(screen, key=lambda z: z["brier"])
        alt = {j: selected(fn, cfg, z, int(j), best) for j, z in mice.items()}
        bg = {j: stage_two(fn, cfg, z, root, int(j)) for j, z in mice.items()}
        net = train(*teacher(fn, m, cfg))
        weights = {k: v.tolist() for k, v in net.state_dict().items()}
        proposals = {j: stage_three(fn, net, cfg, z, int(j)) for j, z in mice.items()}
        op = {j: operating_check(fn, cfg, z, int(j)) for j, z in mice.items()}
        save(first, screen, alt, bg, proposals, weights, op)


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    navy, orange, teal, gray = "#23446a", "#b85114", "#00796e", "#697485"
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
        figsize=(12.2, 3.55),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.14, 1.12]},
    )
    for ax, title in zip(
        [a, b, c],
        [
            "A   Identity at 40% false links",
            "B   Background conditioning",
            "C   Change in marginal error",
        ],
    ):
        ax.set_title(title, fontsize=11.7, pad=14, fontweight="bold", loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ed", lw=0.8)
        ax.tick_params(length=0, pad=6)
    for k, j in enumerate(["11", "12"]):
        color = [navy, teal][k]
        x = np.arange(3) + 0.19 * (2 * k - 1)
        vals = [
            100 * data["operating"][j][m]["recovery_at_40"]
            for m in ["local", "short", "long"]
        ]
        a.bar(x, vals, 0.35, color=color, label="Mouse " + j)
        for x0, y in zip(x, vals):
            a.text(x0, y + 0.6, f"{y:.1f}", ha="center", fontsize=9, color=color)
        z = data["background"][j]["tracking"]
        values = [z[m]["brier"] for m in ["pooled", "energy", "motion", "shuffled"]]
        b.plot(
            np.arange(4),
            values,
            "o-" if k == 0 else "s--",
            color=color,
            lw=1.6,
            label="Mouse " + j,
            ms=6,
        )
        p = data["proposals"][j]
        delta, lo, hi = p["delta_tv"]
        c.errorbar(
            k,
            delta,
            yerr=[[delta - lo], [hi - delta]],
            fmt="o",
            ms=7,
            lw=2,
            capsize=5,
            color=color,
        )
        c.text(k, hi + 0.0016, f"{delta:+.4f}", ha="center", color=color)
    a.set(
        xticks=range(3),
        xticklabels=["Local", "Short", "Long"],
        ylim=(0, 35),
        ylabel="Correct returns (%)",
    )
    a.legend(frameon=False, ncol=2, loc="upper center", fontsize=9, columnspacing=1)
    b.set(
        xticks=range(4),
        xticklabels=["Pooled", "Energy", "+ motion", "Shuffled"],
        ylabel="Association Brier score",
        xlim=(-0.28, 3.36),
    )
    b.tick_params(axis="x", labelsize=9)
    b.legend(frameon=False, fontsize=9)
    c.set(
        xticks=[0, 1],
        xticklabels=["Mouse 11", "Mouse 12"],
        ylim=(-0.021, 0.006),
        xlim=(-0.5, 1.5),
        ylabel="TV distance, learned minus prior",
    )
    c.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    c.axhline(0, color=gray, ls="--", lw=1)
    c.text(0.5, -0.020, "Lower favors learned proposals", ha="center", fontsize=9)
    fig.savefig(OUT / "moving_bridge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
