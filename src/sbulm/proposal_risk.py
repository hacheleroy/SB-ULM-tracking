"""Importance proposals for the hybrid bridge and Brier risk under finite sampling."""

from pathlib import Path
import json
import tempfile
import sys
from time import perf_counter
import numpy as np
import torch
from scipy.special import softmax, logsumexp
from . import scene_gate as sg
from . import mouse_iq
from .scene_gate import hb, ap, mb, cf, measured, N, H, OUT

# Acquisition 1, frames 0..95 only. Reuse the original delay-and-sum grid.
SIZES = {13: 178576812389, 14: 174948607146, 15: 176008012238}


def acquire(root, j, acquisition=1):
    import h5py, hdf5plugin

    if acquisition != 1 and (j, acquisition) != (15, 2):
        raise ValueError("Unsupported acquisition")
    suffix = str(j) if acquisition == 1 else f"{j}_acq{acquisition}"
    file = root / f"iq{suffix}.npy"
    if not file.exists():
        # The original reader knows only mice 10 and 11.
        reader = mouse_iq.RangeReader(root / f"cache{suffix}", 10)
        reader.size = SIZES[j] if acquisition == 1 else 176118035336
        reader.url = reader.url.replace(
            "mouse_10_acquisition_1_", f"mouse_{j}_acquisition_{acquisition}_"
        )
        with h5py.File(reader) as f:
            t = f["tracks/track_0"]
            a = t["data/raw_data"]
            if a.shape[1:] != (11, 320, 128, 2) or a.chunks[0] != 1:
                raise ValueError(f"Unexpected geometry {a.shape} / {a.chunks}")
            offsets = [a.id.get_chunk_info_by_coord((i, 0, 0, 0, 0)) for i in range(96)]
            end = max(k.byte_offset + k.size for k in offsets)
            if end > 160 * 1024**2:
                raise ValueError("Noncontiguous first 96 frames")
            reader.warm(0, end)
            iq = mouse_iq.beamform(t, f["probe/probe_geometry"][:, 0])
            if iq.shape != (200, 200, 96) or not np.isfinite(iq).all():
                raise ValueError("Invalid movie")
            np.save(file, iq)
    return file


def risk_audit(p, replicas, y):
    """Separate sampling variation from the mean displacement, with the
    label fixed for each scene. The cross term is a U-statistic."""
    delta = replicas - p[:, None]
    R = delta.shape[1]
    if R < 2:
        raise ValueError("Need independent replicas")
    mu = delta.mean(1)

    def dot(a, b):
        return (a * b).sum(-1).mean()

    var = dot(delta - mu[:, None], delta - mu[:, None]) * R / (R - 1)
    cross = dot(mu, mu) - var / R
    second = dot(delta, delta)
    alignment = dot(mu, np.eye(N + 2)[y] - p)
    base = dot(np.eye(N + 2)[y] - p, np.eye(N + 2)[y] - p)
    np.testing.assert_allclose(cross + var, second, atol=1.0e-12)
    best = float(np.clip(alignment / max(1.0e-14, second), 0, 1))
    return dict(
        variance=var,
        mean_square=cross,
        total=second,
        alignment=alignment,
        best=best,
        base=base,
        optimum=base + best * (second * best - 2 * alignment),
    )


def identical_ess():
    # Exact enumeration of iid self-normalized sampling for a Bernoulli
    # event with proposal probability 1/2 and importance ratios 3:1.
    from scipy.stats import binom

    out = {}
    for n in (4, 16, 64, 256):
        k = np.arange(n + 1)
        mass = binom.pmf(k, n, 0.5)
        q = 3 * k / (n + 2 * k)
        ess = (n + 2 * k) ** 2 / (n + 8 * k)
        out[str(n)] = {}
        for truth in (0.35, 0.65, 0.75):
            b = (truth - 0.5) * np.dot(mass, q - 0.5)
            a = np.dot(mass, (q - 0.5) ** 2)
            out[str(n)][str(truth)] = dict(
                weight=float(np.clip(b / a, 0, 1)),
                ess=mass @ ess,
                mean=mass @ q,
                variance=mass @ ((q - mass @ q) ** 2),
            )
    return out


def base_options(design, dur, params):
    # Positive delayed exits have a conditional duration distribution.
    logits = design @ params
    return np.concatenate(
        [
            logits[:, :, :N],
            logits[:, :, N + 1 :],
            logits[:, :, N : N + 1] + np.log(dur.clip(min=1.0e-100)),
        ],
        axis=-1,
    )


def edge_features(obs, cfg, base):
    x, _, _ = mb.proposal_inputs(mb.arrays(obs, cfg))
    return np.concatenate([x, base[..., None].clip(-10, 6) / 4], axis=3).astype("f")


def reduce_options(a):
    # Collapse the seven private options to a single log mass and split
    # into two equal halves for the existing subset-partition routine.
    private = torch.logsumexp(a[:, :, N:], dim=-1, keepdim=True) - np.log(2.0)
    return torch.cat([a[:, :, :N], private, private], -1)


def partition(a):
    return ap.partition(reduce_options(a))


def gather(scores, y):
    return scores.gather(2, y.transpose(1, 2)).sum(1)


def model():
    net = torch.nn.Sequential(
        torch.nn.Linear(68, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 16),
        torch.nn.SiLU(),
        torch.nn.Linear(16, 1),
    )
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    return net


def potential(net, x):
    a = net(x).squeeze(-1)
    return 1.5 * torch.tanh((a - a[:, :, N : N + 1]) / 1.5)


def log_second(shift, base, labels, energy):
    # Empirical log importance second moment, relative to q0.
    return (
        partition(base + shift)
        - partition(base)
        + torch.logsumexp(2 * energy - gather(shift, labels), 1)
        - torch.logsumexp(2 * energy, 1)
    )


def train_pack(obs, cfg, data):
    design, dur = hb.features(obs, cfg)
    params = sg.frozen()["params"]
    base = base_options(design, dur, params)
    x = edge_features(obs, cfg, base)
    labels = data["labels"]
    energy = (
        hb.statistics(labels, obs[2], data["scores"]) @ sg.frozen()["joint"]["beta"]
    )
    np.testing.assert_allclose(design, data["design"], atol=1.0e-6)
    return x, base, labels, energy


def train(parts):
    torch.manual_seed(91207)
    x, base, labels, energy = [torch.from_numpy(np.concatenate(z)) for z in zip(*parts)]
    labels = labels.long()
    val = torch.arange(len(x)) % 5 == 0
    ids = torch.where(~val)[0]
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    trace = []
    best = None
    low = 1.0e9
    for epoch in range(16):
        for idx in ids[torch.randperm(len(ids))].split(32):
            shift = potential(net, x[idx]).double()
            loss = (
                log_second(shift, base[idx], labels[idx], energy[idx]).mean()
                + 0.025 * shift.square().mean()
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            shift = potential(net, x[val]).double()
            score = log_second(shift, base[val], labels[val], energy[val]).mean().item()
            trace.append(score)
            if score < low:
                low = score
                best = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    return net.eval(), dict(
        validation=trace, weights={k: v.tolist() for k, v in best.items()}
    )


def draw(a, k, rng):
    logits = np.concatenate(
        [
            a[:, :, :N],
            logsumexp(a[:, :, N + 1 :], axis=2, keepdims=True),
            a[:, :, N : N + 1],
        ],
        axis=2,
    )
    return hb.draw_covers(logits, softmax(a[:, :, N + 1 :], axis=2), k, rng)


def log_ratio(base, shift, labels):
    """log (q0 / (.25*q0 + .75*qtheta)) with both partition functions."""
    a = torch.as_tensor(base)
    u = torch.as_tensor(shift)
    logz = (partition(a + u) - partition(a)).numpy()
    tilt = gather(u, torch.as_tensor(labels, dtype=torch.long)).numpy() - logz[:, None]
    return -np.logaddexp(np.log(0.25), np.log(0.75) + tilt)


def propose(base, shift, k, seed):
    if k % 4:
        raise ValueError("Stratification requires a multiple of four")
    rng = np.random.default_rng(seed)
    labels = draw(base, k, rng)
    if shift is None:
        return labels, np.zeros(labels.shape[:2])
    # Preserve a quarter of baseline draws and interleave strata for
    # independent, balanced, nested budget comparisons.
    labels.reshape(len(base), -1, 4, N)[:, :, 1:, :] = draw(
        base + shift, 3 * k // 4, rng
    ).reshape(len(base), -1, 3, N)
    return labels, log_ratio(base, shift, labels)


def bank(fn, args, t, base, shift, k, seed):
    labels, ratio = propose(base, shift, k, seed)
    rng = np.random.default_rng(seed + 500000)
    scores = np.empty((len(labels), k, 2))
    for i, options in enumerate(labels):
        e = rng.standard_normal((k, N, H, 2))
        scores[i] = hb.field_scores(fn, args, i, options, e)
    logw = hb.statistics(labels, t, scores) @ sg.frozen()["joint"]["beta"] + ratio
    return labels, logw


def simulate_pair(fn, net, obs, cfg, seed, k=1024):
    design, dur = hb.features(obs, cfg)
    base = base_options(design, dur, sg.frozen()["params"])
    args = mb.arrays(obs, cfg)
    start = perf_counter()
    plain = bank(fn, args, obs[2], base, None, k, seed)
    mid = perf_counter()
    with torch.no_grad():
        x = edge_features(obs, cfg, base)
        shift = potential(net, torch.from_numpy(x)).double().numpy()
    learned = bank(fn, args, obs[2], base, shift, k, seed)
    end = perf_counter()
    elapsed = np.array([mid - start, end - mid]) * 1000 / len(base)
    p = ap.marginal(design @ sg.frozen()["params"])
    return dict(
        p=p,
        local_labels=plain[0],
        local_logw=plain[1],
        learned_labels=learned[0],
        learned_logw=learned[1],
        ms=elapsed,
    )


def experiment(root, j, cfg, fn, net, n=256):
    test, adapted = sg.prepare(root, j, cfg)
    obs, truth = sg.simulate(test, 91000 + j, n)
    result = simulate_pair(fn, net, obs, adapted, 92000 + j)
    return dict(result, y=truth[0], snippets=len(sg.phase_pool(test)))


def restore(params):
    net = model()
    net.load_state_dict({k: torch.tensor(v) for k, v in params["weights"].items()})
    return net.eval()


def summaries(labels, logw):
    w = softmax(logw, axis=1)
    p = hb.aggregate(hb.index_array(labels), w)
    return p, 1.0 / (w * w).sum(1)


def ess_gate(ess, k):
    fit = json.loads((OUT / "scene_gate.json").read_text())["model"]["ess"]
    return sg.gate(np.log(ess[:, None] / k), fit)


def interval(x):
    a = np.asarray(x)
    ids = np.random.default_rng(913).integers(len(a), size=(2000, len(a)))
    return [a.mean(), *np.quantile(a[ids].mean(1), [0.025, 0.975])]


def diversity(labels, logw):
    # Count distinct assignment covers, ignoring duration and motion.
    y = hb.categories(labels).astype(np.int64)
    code = y @ (10 ** np.arange(N))
    w = softmax(logw, axis=1)
    numbers = []
    effective = []
    for c, v in zip(code, w):
        u, idx = np.unique(c, return_inverse=True)
        numbers.append(len(u))
        sums = np.bincount(idx, weights=v)
        effective.append(1.0 / np.dot(sums, sums))
    return np.asarray(numbers), np.asarray(effective)


def evaluate(data):
    p, y = data["p"], data["y"]
    out = dict(
        n=len(p),
        phase_snippets=int(data["snippets"]),
        ms=data["ms"].tolist(),
        models={},
        sampling={},
        risk={},
    )
    empirical = {}
    metrics = {}

    def add(name, r):
        z, raw = cf.marginal_metrics(r, y)
        z["max_excess"] = float(max(0.0, r[:, :, :N].sum(1).max() - 1))
        out["models"][name] = z
        empirical[name] = raw

    add("local", p)
    for key in ["local", "learned"]:
        labels, logw = data[key + "_labels"], data[key + "_logw"]
        n, k = logw.shape
        q, ess = summaries(labels, logw)
        w = ess_gate(ess, k)
        unique, eff = diversity(labels, logw)
        metrics[key] = dict(ess=ess, unique=unique, effective_covers=eff, gate=w)
        out["sampling"][key] = {
            m: dict(mean=v.mean(), quantiles=np.quantile(v, [0.1, 0.5, 0.9]).tolist())
            for m, v in metrics[key].items()
        }
        add(key + "_field", q)
        add(key + "_half", sg.mix(p, q, 0.5))
        add(key + "_gate", sg.mix(p, q, w))
        audit = {}
        for size in [32, 128, 512]:
            bank = labels.reshape(-1, size, N)
            approx, e = summaries(bank, logw.reshape(-1, size))
            approx = approx.reshape(n, -1, N, N + 2)
            z = risk_audit(p, approx, y)
            z["mean_ess"] = e.mean()
            z["scatter"] = ((approx[:, ::2] - approx[:, 1::2]) ** 2).sum(-1).mean() / 2
            audit[str(size)] = z
        out["risk"][key] = audit
    out["sampling_gain"] = {
        m: interval(v - metrics["local"][m]) for m, v in metrics["learned"].items()
    }
    out["gate_difference"] = cf.paired(empirical, "learned_gate")
    out["original_gate_difference"] = cf.paired(empirical, "local_gate")
    out["field_difference"] = cf.paired(empirical, "learned_field")
    return out


def compile_native(folder):
    import ctypes
    import subprocess

    lib = Path(folder) / "predict.so"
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
    fn = ctypes.CDLL(str(lib)).predict_native
    fn.restype = None
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 13
    return fn


def select_sites(a):
    # Eight separated spatial sites with known time of peak intensity.
    mag = abs(a).max(1)
    score = mag[:, 5:20, 5:20].copy()
    z, x = np.mgrid[:15, :15]
    out = []
    for _ in range(N):
        i, j = np.unravel_index(score.reshape(len(a), -1).argmax(1), (15, 15))
        score[(z - i[:, None, None]) ** 2 + (x - j[:, None, None]) ** 2 <= 4] = -np.inf
        out.append(np.column_stack([i + 5, j + 5]))
    return np.stack(out, 1)


def native_obs(clips):
    # Frame index 4 is not read even during site selection.
    prefix = clips[:, :4]
    future = clips[:, 5:]
    start = select_sites(prefix[:, 3:])
    dest = select_sites(future)
    ix = np.arange(len(clips))[:, None]

    def series(a, pos):
        return a[ix, :, pos[:, :, 0], pos[:, :, 1]]

    marks = series(prefix, start)
    phase = np.exp(1j * np.angle(marks))
    t = abs(series(future, dest)).argmax(2) + 2
    # Supply an interpolated placeholder to the local proposal only.
    interpolated = (prefix[:, 3] + future[:, 0]) / 2
    field = np.concatenate([interpolated[:, None], future], axis=1)
    return start - 12, np.zeros_like(start), t, dest - 12, phase, field


def masked_arrays(obs, cfg):
    mask = np.r_[0.0, np.ones(H - 1)]
    P = (np.diag(mask) - np.outer(mask, mask) / (H - 1)) / cfg["spectrum"][
        :, :, None, None
    ]
    h = np.fft.fft2(cfg["psf"])
    data = np.einsum("xyij,bjxy->bixy", P, np.fft.fft2(obs[-1]), optimize=True)
    cache = np.fft.ifft2(h.conj() * data), np.fft.ifft2(
        P.transpose(2, 3, 0, 1) * abs(h) ** 2
    )
    return mb.arrays(obs, cfg, cache)


def conditional_images(fn, args, i, labels, noise):
    x, v, r, t, theta, trust, anchor, data, gram, _ = args
    k = len(labels)
    items = [
        x[i],
        v[i],
        r[i],
        t[i],
        theta,
        trust[i],
        anchor[i],
        data[i],
        gram,
        labels,
        noise,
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
        (k, N),
        (k, N, H, 2),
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
    ordered = np.sort(labels, axis=1)
    if (
        any(a.shape != s or not np.isfinite(a).all() for a, s in zip(buffers, shapes))
        or not np.issubdtype(labels.dtype, np.integer)
        or labels.min() < 0
        or labels.max() >= N + H + 1
        or np.any((ordered[:, :-1] == ordered[:, 1:]) & (ordered[:, 1:] < N))
        or t[i].min() < 2
        or t[i].max() > H
    ):
        raise ValueError("Invalid native inputs")
    ll = np.empty(k)
    images = np.zeros((k, 25, 25), complex)
    fn(k, *[a.ctypes.data for a in buffers], ll.ctypes.data, images.ctypes.data)
    if not np.isfinite(ll).all() or not np.isfinite(images).all():
        raise FloatingPointError()
    return ll, images


def native(root, j, cfg, fn, net, k=512):
    movie = mb.tf.split_movie(np.load(root / f"iq{j}.npy"))
    tiles = mb.tf.tiles(movie[48:88]).reshape(-1, 10, 25, 25)
    obs = native_obs(tiles)
    args = masked_arrays(obs, cfg)
    fit = sg.frozen()
    design, dur = hb.features(obs, cfg)
    base = base_options(design, dur, fit["params"])
    with torch.no_grad():
        # Use the masked precision for proposal features too.
        x = mb.proposal_inputs(args)[0]
        f = np.concatenate([x, base[..., None].clip(-10, 6) / 4], axis=3).astype("f")
        shift = potential(net, torch.from_numpy(f)).double().numpy()
    out = {}
    forecast = dict(interpolation=obs[-1][:, 0], mean=tiles[:, 5:].mean(1))
    for key, u in [("local", None), ("learned", shift)]:
        labels, ratio = propose(base, u, k, 94200 + j)
        rng = np.random.default_rng(94300 + j)
        images = []
        log = []
        for i, y in enumerate(labels):
            ll, maps = conditional_images(
                fn, args, i, y, rng.standard_normal((k, N, H, 2))
            )
            log.append(ll)
            images.append(maps)
        # A scene-wide additive constant in ll cancels in softmax.
        st = hb.statistics(labels, obs[2], np.stack([log, log], -1))
        w = softmax(st @ fit["joint"]["beta"] + ratio, 1)
        ess = 1.0 / (w * w).sum(1)
        impulse = np.einsum("bk,bkij->bij", w, np.stack(images))
        forecast[key] = forecast["mean"] + np.fft.ifft2(
            np.fft.fft2(impulse) * np.fft.fft2(cfg["psf"])
        )
        out[key + "_ess"] = ess.mean()
    truth = tiles[:, 4]

    def power(z):
        return (abs(z[:, 5:20, 5:20]) ** 2).sum((1, 2)).reshape(64, -1).sum(1)

    den = power(truth)
    out["energy"] = den.tolist()
    for key, pred in forecast.items():
        diff = power(truth - pred)
        out[key] = dict(nmse=diff.sum() / den.sum(), sse=diff.tolist())
    return out


def controls(data):
    """Freeze the gate while changing the sampler, and conversely."""
    p, y = data["p"], data["y"]
    qs = []
    ws = []
    for m in ["local", "learned"]:
        q, ess = summaries(data[m + "_labels"], data[m + "_logw"])
        qs.append(q)
        ws.append(ess_gate(ess, data[m + "_logw"].shape[1]))
    risks = {}
    out = {}
    for i in [0, 1]:
        for j in [0, 1]:
            key = str(i) + str(j)
            pred = sg.mix(p, qs[i], ws[j])
            risks[key] = ((pred - np.eye(N + 2)[y]) ** 2).sum(-1).mean(1)
            out[key] = risks[key].mean()
    out["change_gate"] = interval(risks["11"] - risks["10"])
    out["change_draws"] = interval(risks["10"] - risks["00"])
    n = len(y)
    boot = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(914).multinomial(n, np.full(n, 1.0 / n), 2000),
        ]
    )
    rates = {}
    for name, r in [
        ("local", p),
        ("half", sg.mix(p, qs[0], 0.5)),
        ("original_gate", sg.mix(p, qs[0], ws[0])),
        ("learned_gate", sg.mix(p, qs[1], ws[1])),
    ]:
        rates[name] = hb.matched(r, y, boot, True)
    out["at10"] = {k: v[0, 1] for k, v in rates.items()}
    out["at40"] = {k: v[0, 0] for k, v in rates.items()}
    for k in ["local", "half", "learned_gate"]:
        out["original_minus_" + k] = {
            name: hb.paired_interval(rates["original_gate"][:, i] - rates[k][:, i])
            for i, name in enumerate(["at40", "at10"])
        }
    return out


def native_audit(root, j):
    raw = np.load(root / f"iq{j}.npy")
    movie = mb.tf.split_movie(raw)
    power = (abs(movie) ** 2).mean((1, 2))
    clips = mb.tf.tiles(movie[48:88]).reshape(-1, 10, 25, 25)[:, :, 5:20, 5:20]
    target = clips[:, 4]
    pred = (clips[:, 3] + clips[:, 5]) / 2
    e = (abs(target) ** 2).sum((1, 2))
    d = (abs(pred - target) ** 2).sum((1, 2))
    corr = (movie[49:] * movie[48:-1].conj()).mean((1, 2))
    return dict(
        energy_ratio=power[48:].mean() / power[:48].mean(),
        frame_power=power.tolist(),
        coherence=(abs(corr) / np.sqrt(power[49:] * power[48:-1])).mean(),
        interp_median=np.median(d / e),
        interp_p90=np.quantile(d / e, 0.9),
        highest_energy_share=e.max() / e.sum(),
    )


def train_all(root, cfg, fn):
    parts = []
    for name, m, setting, seed, n in sg.batches(root, 10, cfg):
        obs, _ = sg.simulate(m, seed, n)
        data = sg.generate(fn, obs, setting, 100000 + seed)
        parts.append(train_pack(obs, setting, data))
    return train(parts)


def main(root):
    cfg = mb.fit(measured(root, 10))
    with tempfile.TemporaryDirectory() as f:
        fn = hb.compile_scores(f)
        net, result = train_all(root, cfg, fn)
        image_fn = compile_native(f)
        tests = {}
        for j in SIZES:
            acquire(root, j)
            d = experiment(root, j, cfg, fn, net)
            _, setting = sg.prepare(root, j, cfg)
            tests[str(j)] = dict(
                evaluate(d),
                centering=center_control(fn, root, j, cfg, d),
                controls=controls(d),
                native=native(root, j, setting, image_fn, net),
                audit=native_audit(root, j),
            )
        acquire(root, 15, 2)
        confirm = dict(
            audit=native_audit(root, "15_acq2"),
            centering=center_control(fn, root, "15_acq2", cfg),
        )
        save(result, tests, confirm)


def center_control(fn, root, j, cfg, baseline=None, n=256):
    # Exploratory: same simulated draws, remove the observed six-frame
    # temporal mean before local feature extraction, including injected IQ.
    test, adapted = sg.prepare(root, j, cfg)
    code = j if isinstance(j, int) else 25
    obs, truth = sg.simulate(test, 91000 + code, n)
    if baseline is None:
        d = sg.generate(fn, obs, adapted, 92000 + code)
        logw = (
            hb.statistics(d["labels"], d["t"], d["scores"])
            @ sg.frozen()["joint"]["beta"]
        )
        baseline = dict(
            local_labels=d["labels"], local_logw=logw, p=hb.local(d), y=truth[0]
        )
    np.testing.assert_array_equal(truth[0], baseline["y"])
    centered = (*obs[:-1], obs[-1] - obs[-1].mean(1, keepdims=True))
    data = sg.generate(fn, centered, adapted, 92000 + code)
    p = hb.local(data)
    q, ess = hb.predict(data, sg.frozen()["joint"])
    q0, ess0 = summaries(baseline["local_labels"], baseline["local_logw"])
    original = sg.mix(baseline["p"], q0, ess_gate(ess0, 1024))
    scores = {}
    raw = {}
    for name, r in [
        ("original", original),
        ("centered_local", p),
        ("centered_gate", sg.mix(p, q, ess_gate(ess, 1024))),
    ]:
        scores[name], raw[name] = cf.marginal_metrics(r, truth[0])
    boot = np.vstack(
        [
            np.ones(n),
            np.random.default_rng(915).multinomial(n, np.full(n, 1.0 / n), 2000),
        ]
    )
    curves = {}
    for key, pred in [
        ("original", original),
        ("centered_local", p),
        ("centered_gate", sg.mix(p, q, ess_gate(ess, 1024))),
    ]:
        curves[key] = hb.matched(pred, truth[0], boot, True)[:, 1]
    return dict(
        scores=scores,
        difference=cf.paired(raw, "centered_gate"),
        matched={name: hb.paired_interval(u) for name, u in curves.items()},
        matched_difference={
            name: hb.paired_interval(curves["centered_gate"] - u)
            for name, u in curves.items()
            if name != "centered_gate"
        },
    )


def save(result, tests, confirm):
    data = dict(
        training=result, tests=tests, bernoulli=identical_ess(), acquisition_2=confirm
    )
    (OUT / "proposal_risk.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    figure(tests)
    centering_figure(tests, confirm)


def centering_figure(tests, confirm):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    runs = [tests[str(j)] for j in SIZES] + [confirm]
    labels = ["13 / 1", "14 / 1", "15 / 1", "15 / 2"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.4), layout="constrained")
    for ax, title in zip(
        axes,
        [
            "A   Residual IQ power",
            "B   Change in Brier score",
            "C   Change in identity recovery",
        ],
    ):
        ax.set_title(title, fontsize=11.3, pad=13, fontweight="bold", loc="left")
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e0e6", lw=0.7)
        ax.set_xticks(range(4), labels)
        ax.set_xlabel("Mouse / acquisition", labelpad=6)
        ax.axvspan(2.52, 3.48, color="#edf1f6", zorder=-2)
        ax.set_xlim(-0.48, 3.48)
    a, b, c = axes
    a.set_yscale("log")
    a.set(ylabel="Frames 49–96 / frames 1–48", ylim=(1, 1200))
    a.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    values = [r["audit"]["energy_ratio"] for r in runs]
    a.bar(range(4), values, 0.54, color="#244d73")
    for x, y in enumerate(values):
        a.text(x, y * 1.18, f"{y:.1f}×", ha="center", color="#244d73", fontsize=9)
    b.set_ylabel("Centered − original (lower is better)")
    c.set_ylabel("At 10% false links (higher is better)")
    c.set_yticks(np.arange(-0.06, 0.11, 0.02))
    c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, series, color in [
        (
            b,
            [r["centering"]["difference"]["original"]["brier"] for r in runs],
            "#00786b",
        ),
        (
            c,
            [r["centering"]["matched_difference"]["original"] for r in runs],
            "#93411a",
        ),
    ]:
        ax.axhline(0, lw=1, ls="--", color="#5b6570")
        v, lo, hi = np.array(series).T
        ax.errorbar(range(4), v, yerr=[v - lo, hi - v], capsize=4, fmt="o", color=color)
        ax.margins(y=0.12)
    fig.savefig(OUT / "iq_centering.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure(tests):
    import matplotlib.pyplot as plt

    navy, orange, teal = "#244d73", "#c1531d", "#00786b"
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
        figsize=(12.4, 3.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.15, 1.05]},
    )
    movies = [str(j) for j in SIZES]
    for ax, title in zip(
        (a, b, c),
        [
            "A   Effective sample size",
            "B   Change in Brier vs 50:50",
            "C   Missing native IQ frame",
        ],
    ):
        ax.set_title(title, fontsize=11.3, pad=13, fontweight="bold", loc="left")
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e0e6", lw=0.7)
        ax.set_xticks([0, 1, 2], movies)
        ax.set_xlabel("Mouse", labelpad=6)
    a.set(ylabel="Mean ESS of 1,024 draws", ylim=(0, 405))
    b.set(ylabel="Brier difference", ylim=(-0.041, 0.018))
    b.axhline(0, lw=1, ls="--", color="#5b6570")
    c.set_yscale("log")
    c.set(ylabel="Normalized squared error", ylim=(0.0007, 2.2))
    c.set_yticks([0.001, 0.01, 0.1, 1.0], [".001", ".01", ".1", "1"])
    for i, (name, label, col) in enumerate(
        [
            ("local", "Original proposals", navy),
            ("learned", "Learned proposals", orange),
        ]
    ):
        pos = np.arange(3) + 0.18 * (2 * i - 1)
        values = [tests[j]["sampling"][name]["ess"]["mean"] for j in movies]
        a.bar(pos, values, 0.34, color=col, label=label)
        for x, y in zip(pos, values):
            a.text(x, y + 6, f"{y:.0f}", color=col, ha="center", fontsize=9)
        key = ["original_gate_difference", "gate_difference"][i]
        v, lo, hi = np.array([tests[j][key]["local_half"]["brier"] for j in movies]).T
        b.errorbar(
            pos,
            v,
            yerr=[v - lo, hi - v],
            capsize=3,
            color=col,
            fmt=["o", "s"][i],
            label=["ESS gate, original", "ESS gate, learned"][i],
        )
    for i, (name, label, col, shape) in enumerate(
        [
            ("interpolation", "Interpolation", teal, "D"),
            ("local", "Field, original", navy, "o"),
            ("learned", "Field, learned", orange, "s"),
        ]
    ):
        c.plot(
            np.arange(3) + 0.17 * (i - 1),
            [tests[j]["native"][name]["nmse"] for j in movies],
            shape,
            color=col,
            label=label,
            ms=6,
        )
    for ax in [a, b, c]:
        ax.legend(
            loc="upper left" if ax != c else "lower left",
            fontsize=9,
            frameon=False,
            handlelength=1.1,
            borderaxespad=0.25,
            labelspacing=0.3,
        )
    fig.savefig(OUT / "proposal_risk.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
