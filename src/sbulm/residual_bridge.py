"""Ambiguity of a two-source swap and a learned exclusive residual bridge."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.ndimage import map_coordinates
import torch
from torch import nn
from . import joint_background as jb
from .joint_background import tf, cf, mb, ap, sg, hb, OUT, IDS, H, N, L

SEPARATION = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
MEMORY = [0.0, 0.25, 0.5, 0.75, 1.0]


def pair_design(cfg, d):
    # Two known outgoing paths sharing their origin. Condition on all other IQ.
    pos = np.zeros((2, H, 2))
    pos[:, :, 1] = np.array([-1, 1])[:, None] * d * np.arange(1, H + 1) / (2 * H)
    atoms = np.array([[cf.atom(cfg["psf"], p) for p in path] for path in pos])
    atoms *= np.array([1.3] * (H - 1) + [5.0])[None, :, None, None]
    return tf.fft(atoms), pos


def pair_gain(cfg, pos, memory):
    # Same gain dynamics as moving_bridge.cpp for both sources. Each column
    # maps one independent innovation into the six complex gains.
    theta = cfg["theta"]
    step = np.diff(pos, axis=1, prepend=np.zeros((2, 1, 2)))
    rho = theta[0] * np.exp(
        -theta[1] * (step**2).sum(-1) + 1j * (theta[2] + step @ theta[3:5])
    )
    rho[:, 0] *= memory
    rho[:, 1:] *= theta[5]
    A = np.zeros((2, H, H), complex)
    for h in range(H):
        if h:
            A[:, h] = A[:, h - 1] * rho[:, h, None]
        A[:, h, h] = np.sqrt(1 - abs(rho[:, h]) ** 2)
    K = np.einsum("sij,st,skj->sitk", A, np.eye(2), A.conj()).reshape(2 * H, 2 * H)
    return (np.cumprod(rho, axis=1) * np.array([[1], [-1]])).ravel(), K


def contrast(G, m, K):
    # A* (C + A K A*)^-1 A = (I + G K)^-1 G, G=A* C^-1 A
    return max(
        0.0, float(np.vdot(m, np.linalg.solve(np.eye(len(m)) + G @ K, G @ m)).real)
    )


def bayes_error(D, phase):
    # Proper complex noise has half the variance per real component.
    return ndtr(-np.sqrt(2 * D) * abs(np.sin(phase / 2)))


def ambiguity(movie, model, cfg):
    clips = tf.tiles(movie[48:]).reshape(-1, H, L, L)
    levels, counts = np.unique(jb.level(clips, model[1].mean()), return_counts=True)
    pair = [pair_design(cfg, d) for d in SEPARATION]
    phase = (np.arange(256) + 0.5) * 2 * np.pi / 256
    err = np.zeros((len(MEMORY), len(SEPARATION)))
    opposite = err.copy()
    for level, count in zip(levels, counts):
        P, _ = jb.operators(jb.augmented(model, level), False)
        for j, (F, pos) in enumerate(pair):
            G = np.einsum(
                "sixy,xyij,tjxy->sitj", F.conj(), P, F, optimize=True
            ).reshape(2 * H, 2 * H)
            for i, a in enumerate(MEMORY):
                D = contrast(G, *pair_gain(cfg, pos, a))
                err[i, j] += count * bayes_error(D, phase).mean() / len(clips)
                opposite[i, j] += count * bayes_error(D, np.pi) / len(clips)
    return dict(uniform=err.tolist(), opposite=opposite.tolist())


def prepare(root, code, cfg):
    j = IDS.get(code, code)
    movie = tf.split_movie(np.load(root / f"iq{j}.npy"))
    model = jb.covariance(movie[:48])
    test, adapted = sg.prepare(root, j, cfg)
    return movie, model, test, adapted


FRESH = {19: 183202428242, 20: 183119576043}
TEST = [*IDS, *FRESH]


def residual(model, psf, z, t, r):
    """Integrate a complex gain (variance 25) at each candidate bright event."""
    n = len(t)
    scale = jb.level(z, model[1].mean())
    freq = np.fft.fft2(psf)
    reduced = np.empty_like(z)
    bright = np.zeros_like(z)
    for a in np.unique(scale):
        ids = np.flatnonzero(scale == a)
        P, _ = jb.operators(jb.augmented(model, a), False)
        # Atoms on event frames in orthonormal Fourier coordinates.
        D = tf.fft(
            np.array([[cf.atom(psf, p) for p in locations] for locations in r[ids]])
        )
        times = t[ids] - 1
        g = np.empty((len(ids), N, N), complex)
        projected = np.einsum("xyij,bjxy->bixy", P, tf.fft(z[ids]))
        b = np.arange(len(ids))[:, None]
        rhs = (D.conj() * projected[b, times]).sum((-1, -2))
        pt = P.transpose(2, 3, 0, 1)
        for i in range(N):
            g[:, i] = (D[:, i : i + 1].conj() * D * pt[times[:, i : i + 1], times]).sum(
                (-1, -2)
            )
        u = np.linalg.solve(g + np.eye(N) / 25, rhs[..., None])[..., 0]
        fit = np.zeros_like(projected)
        np.add.at(fit, (b, times), D * u[..., None, None])
        bright[ids] = tf.ifft(fit)
        w = projected - np.einsum("xyij,bjxy->bixy", P, fit)
        info = (
            abs(freq)[..., None] ** 2 * np.diagonal(P, axis1=-2, axis2=-1).real
        ).mean((0, 1))
        reduced[ids] = tf.ifft(w * freq.conj() / np.sqrt(info)[:, None, None])
    return reduced, bright


def pack(obs, truth, clean, model, cfg):
    x, v, t, r, prefix, z = obs
    res, bright = residual(model, cfg["psf"], z, t, r)
    centered = (*obs[:-1], z - z.mean(1, keepdims=True))
    design, duration = hb.features(centered, cfg)
    base = design @ sg.frozen()["params"]
    probes, loc = hb.lc.probes(centered, k=4)
    # Six real channels per time, including signed quadratures relative to the anchor.
    ix = np.arange(len(t))[:, None, None, None, None] * H + np.arange(H)
    query = [np.broadcast_to(ix, loc.shape[:-1]), 12 + loc[..., 0], 12 + loc[..., 1]]
    ref = prefix[:, :, -1]
    iq = (
        map_coordinates(res.reshape(-1, L, L), query, order=1)
        * ref[:, :, None, None, None].conj()
    )
    lag = np.column_stack([t, np.full(len(t), H + 1)])[:, None, :, None, None]
    weak = np.arange(1, H + 1) < lag
    bounded = iq / (1 + abs(iq))
    features = (
        np.stack([np.log1p(abs(iq)), bounded.real, bounded.imag], -1) * weak[..., None]
    )
    feat = np.concatenate([probes.numpy(), features], -1)
    history = ap.history(prefix)
    other = np.stack(
        np.broadcast_arrays(base[:, :, :-1].clip(-10, 5) / 4, lag[..., 0, 0] / H), -1
    )
    aux = np.concatenate(
        [other, np.broadcast_to(history[:, :, None], (*other.shape[:3], 5))], -1
    )
    # The learned fields explain the residual after the bright-event fit.
    return dict(
        f=feat.astype("f"),
        aux=aux.astype("f"),
        base=base,
        loc=loc.astype("f"),
        ref=ref.astype("F"),
        t=t,
        duration=duration.astype("f"),
        psf=np.broadcast_to(cfg["psf"].astype("F"), (len(t), L, L)),
        target=z - clean,
        bright=bright,
        y=truth[0],
    )


def dataset(root, code, cfg, n, seed):
    _, model, test, adapted = prepare(root, code, cfg)
    parts = []
    for k in range(0, n, 256):
        size = min(n - k, 256)
        obs, truth = sg.simulate(test, seed + k, size)
        clean, ref = sg.simulate(
            dict(test, psf=np.zeros_like(test["psf"])), seed + k, size
        )
        np.testing.assert_array_equal(ref[0], truth[0])
        for i in range(0, size, 32):
            sl = slice(i, i + 32)
            parts.append(
                pack(
                    mb.subset(obs, sl),
                    mb.subset(truth, sl),
                    clean[-1][sl],
                    model,
                    adapted,
                )
            )
    return {
        key: torch.from_numpy(np.concatenate([p[key] for p in parts]))
        for key in parts[0]
    }


class Bridge(nn.Module):
    """One conditional path law per edge, coupled by the exclusion constraint."""

    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(7 * H + 7, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU()
        )
        self.logit = nn.Linear(24, 1)
        self.gain = nn.Linear(24, 2 * H)
        for layer in (self.logit, self.gain):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, b, mode="joint", training=False):
        f = b["f"]
        if mode == "center":
            f = torch.cat((f[..., :4], torch.zeros_like(f[..., 4:])), dim=-1)
        aux = b["aux"].unsqueeze(3).expand(-1, -1, -1, f.shape[3], -1)
        h = self.enc(torch.cat((f.flatten(-2), aux), -1))
        score = 4 * torch.tanh(self.logit(h).squeeze(-1) / 4)
        edge = score.logsumexp(-1) - np.log(score.shape[-1])
        logits = b["base"] + torch.cat([edge, torch.zeros_like(edge[..., :1])], -1)
        logz = ap.partition(logits)
        p = torch.autograd.grad(
            logz.sum(), logits, create_graph=training, retain_graph=training
        )[0]
        mass = p[:, :, :-1, None].float() * score.softmax(-1)
        if mode == "detached":
            h = h.detach()
            mass = mass.detach()
        gain = torch.view_as_complex(
            self.gain(h).reshape(*h.shape[:-1], H, 2).contiguous()
        )
        weak = torch.arange(1, H + 1)[None, None, :] < b["t"][:, :, None]
        stay = b["duration"].flip(-1).cumsum(-1).flip(-1)
        alive = torch.cat([weak[:, None].expand(-1, N, -1, -1), stay[:, :, None]], 2)
        signal = (
            gain
            * b["ref"][:, :, None, None, None]
            * mass[..., None]
            * alive[:, :, :, None]
        )
        prediction = b["bright"] + render(b["loc"], signal, b["psf"])
        return logits, logz, p, prediction, score.softmax(-1)


def render(loc, coeff, psf):
    """Differentiable coherent sum of bilinear point responses."""
    pos = loc + L // 2
    cell = pos.floor().long()
    u, v = (pos - cell).unbind(-1)
    a, b = cell.unbind(-1)
    img = coeff.new_zeros((len(pos), H * L * L))
    time = torch.arange(H) * L * L
    for i, s in enumerate([1 - u, u]):
        for j, t in enumerate([1 - v, v]):
            idx = ((a + i) % L) * L + ((b + j) % L) + time
            img.scatter_add_(1, idx.flatten(1), (s * t * coeff).flatten(1))
    return torch.fft.ifft2(
        torch.fft.fft2(img.reshape(-1, H, L, L)) * torch.fft.fft2(psf)[:, None]
    )


def sample(b, logits, pathprob, rng):
    """Draw one feasible cover, then the path node and exit time per source."""
    y = ap.sample(logits.detach(), rng)
    i, j = np.indices(y.shape)
    route = hb.lc.categorical(pathprob.detach().numpy()[i, j, y.clip(max=N)], rng).clip(
        max=pathprob.shape[-1] - 1
    )
    duration = hb.lc.categorical(b["duration"].numpy(), rng).clip(max=H - 1) + 1
    d = np.where(
        y < N, b["t"].numpy()[i, y.clip(max=N - 1)], np.where(y == N, duration, 0)
    )
    pos = b["loc"].numpy()[i, j, y.clip(max=N), route]
    return y, d, np.where((np.arange(H) < d[..., None])[..., None], pos, np.nan)


def loss(out, b):
    logits, z, p, signal, _ = out
    y = b["y"]
    nll = (z - logits.gather(-1, y[..., None]).squeeze(-1).sum(-1)).mean() / N
    brier = ((p - nn.functional.one_hot(y, N + 2)) ** 2).sum(-1).mean()
    positive = y < N
    links = p[:, :, :N]
    cond = links.gather(-1, y.clip(max=N - 1)[..., None]).squeeze(-1) / links.sum(
        -1
    ).clamp_min(1e-15)
    identity = -(positive * cond.clamp_min(1e-15).log()).mean()

    def power(x):
        return x[..., 5:20, 5:20].abs().square().sum((1, 2, 3))

    reconstruction = (
        power(signal - b["target"]) / power(b["target"]).clamp_min(1.0e-8)
    ).mean()
    return nll, brier, identity, reconstruction


def subset(data, ids):
    return {k: v[ids] for k, v in data.items()}


def fit(train, valid, mode, epochs=10, seed=9331):
    torch.manual_seed(seed)
    model = Bridge()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    trace = []
    best = np.inf
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(train["y"])).split(64):
            b = subset(train, ids)
            nll, bs, ident, rec = loss(model(b, mode, True), b)
            objective = (
                1.5 * rec
                if mode == "acoustic"
                else 0.4 * nll + bs + 0.6 * ident + 1.5 * rec
            )
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        v = np.mean(
            [
                [q.item() for q in loss(model(b, mode), b)]
                for b in (
                    subset(valid, a) for a in torch.arange(len(valid["y"])).split(64)
                )
            ],
            0,
        )
        trace.append(v.tolist())
        score = v[3] if mode == "acoustic" else v @ [0.4, 1.0, 0.6, 1.5]
        print(mode, epoch + 1, np.round(v, 5), flush=True)
        if score < best:
            best = score
            result = {k: t.tolist() for k, t in model.state_dict().items()}
            step = epoch + 1
    return dict(weights=result, epoch=step, validation=trace)


def restore(result):
    net = Bridge()
    net.load_state_dict({k: torch.tensor(v) for k, v in result["weights"].items()})
    return net.eval()


MODES = ("center", "acoustic", "detached", "joint")


def native(net, movie, model, cfg):
    # The withheld frame is replaced before feature computation. No update of
    # the network, prefix covariance, PSF or normalization from the target.
    clips = tf.tiles(movie[48:88]).reshape(-1, 10, L, L)
    observed = np.delete(clips, 4, axis=1)
    hidden = clips.copy()
    hidden[:, 4] = np.nan
    obs = jb.pr.native_obs(hidden)
    fields = []
    for i in range(0, len(clips), 32):
        sl = slice(i, i + 32)
        part = mb.subset(obs, sl)
        b = pack(part, (np.zeros_like(part[2]),), np.zeros_like(part[-1]), model, cfg)
        features = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}
        fields.append(net(features)[3].detach().numpy())
    signal = np.concatenate(fields)
    levels = jb.level(observed, model[1].mean())
    bg = np.empty_like(clips[:, 4], dtype=complex)
    joint = np.empty_like(bg)
    for a in np.unique(levels):
        rows = levels == a
        _, W = jb.operators(jb.augmented(model, a), True)
        bg[rows], joint[rows] = jb.background_prediction(
            W, observed[rows], signal[rows]
        )
    return jb.errors(
        dict(background=bg, bridge=joint, interpolation=obs[-1][:, 0]), clips[:, 4], 4
    )


def predict(net, data, mode):
    marginal, images = [], []
    for a in torch.arange(len(data["y"])).split(64):
        b = subset(data, a)
        logits, _, p, signal, nodes = net(b, mode)
        marginal.append(p.detach().numpy())
        images.append(signal.detach().numpy())
    return np.concatenate(marginal), np.concatenate(images)


def point(p, y, penalty):
    scores = p.copy()
    scores[:, :, :N] -= penalty
    k = ap.decide(scores)
    link = y < N
    return dict(
        false_link=float((k[~link] < N).mean()),
        recovery=float((k[link] == y[link]).mean()),
    )


def threshold(p, y):
    for i in range(-40, 101):
        if point(p, y, i / 100)["false_link"] <= 0.1:
            return i / 100
    raise ValueError("No feasible operating point")


def estimates(fits, data, reference):
    pred = {"centered": reference, "local": ap.marginal(data["base"])}
    signals = {"bright": data["bright"].numpy()}
    for mode in MODES:
        pred[mode], signals[mode] = predict(restore(fits[mode]), data, mode)
    return pred, signals


def evaluate(fits, data, reference, penalties):
    pred, signals = estimates(fits, data, reference)
    y = data["y"].numpy()
    n = len(y)
    boot = np.vstack(
        [np.ones(n), np.random.default_rng(915).multinomial(n, np.full(n, 1 / n), 2000)]
    )
    results, raw, rates = {}, {}, {}
    for key, p in pred.items():
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-7)
        assert p[:, :, :N].sum(1).max() < 1 + 1e-7
        z, raw[key] = cf.marginal_metrics(p, y)
        rates[key] = hb.matched(p, y, boot, True)[:, 1]
        z.update(at10=hb.paired_interval(rates[key]), fixed=point(p, y, penalties[key]))
        results[key] = z
    intervals = cf.paired(raw, "joint")
    for key, row in intervals.items():
        row["at10"] = hb.paired_interval(rates["joint"] - rates[key])
    target = data["target"].numpy()
    return dict(
        metrics=results,
        delta=intervals,
        field=jb.errors(signals, target),
        weak=jb.errors({k: z[:, 0] for k, z in signals.items()}, target[:, 0]),
    )


def validation(fits, data, reference):
    pred, _ = estimates(fits, data, reference)
    return {k: threshold(p, data["y"].numpy()) for k, p in pred.items()}


def replicate(fit_result, data, mode):
    pred, signal = predict(restore(fit_result), data, mode)
    y = data["y"].numpy()
    z, _ = cf.marginal_metrics(pred, y)
    rate = hb.matched(pred, y, np.ones((1, len(y))), True)[0, 1]

    def power(q):
        return (abs(q[..., 5:20, 5:20]) ** 2).sum(dtype=float)

    target = data["target"].numpy()
    return dict(
        brier=z["brier"],
        ece=z["calibration"]["ece"],
        at10=rate,
        nmse=power(signal - target) / power(target),
    )


def summarize(rows):
    def values(r, key):
        m = r["metrics"][key]
        return dict(
            brier=m["brier"],
            ece=m["calibration"]["ece"],
            at10=m["at10"][0],
            false_link=m["fixed"]["false_link"],
            recovery=m["fixed"]["recovery"],
            **(
                {k: r[k]["nmse"][key][0] for k in ("field", "weak")}
                if key in MODES
                else {}
            ),
        )

    def average(seq):
        return {k: np.mean([z[k] for z in seq]) for k in seq[0]}

    out = {}
    for label, codes in [("all", TEST), ("new", list(FRESH))]:
        out[label] = {
            key: average([values(rows[str(c)], key) for c in codes])
            for key in ("centered", "local", *MODES)
        }
    # Exploratory animal bootstrap of paired acquisition-level summaries.
    z = {}
    for key in ("brier", "at10", "ece", "false_link", "recovery"):
        diffs = []
        for c in TEST:
            if c == 25:
                continue
            diffs.append(
                np.mean(
                    [
                        values(rows[str(i)], "joint")[key]
                        - values(rows[str(i)], "centered")[key]
                        for i in ([15, 25] if c == 15 else [c])
                    ]
                )
            )
        boot = np.random.default_rng(930).choice(diffs, (10000, len(diffs))).mean(1)
        z[key] = [np.mean(diffs), *np.quantile(boot, [0.025, 0.975])]
    return dict(out, paired_animal=z)


def figures(rows, amb, native_scores):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt

    navy, teal, orange, slate = "#244d73", "#00786b", "#b74b19", "#757088"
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

    def panels(titles):
        fig, axes = plt.subplots(
            1, len(titles), figsize=(13.3, 3.9), layout="constrained"
        )
        for a, title in zip(axes, titles):
            a.set_title(title, loc="left", fontweight="bold", pad=12, fontsize=11.6)
            a.tick_params(length=0, pad=5)
            a.set_axisbelow(True)
            a.grid(axis="y", color="#d9e1e8", lw=0.7)
        return fig, axes

    def movie(ax):
        ax.set_xticks(
            range(9), ["13", "14", "15a", "15b", "16", "17", "18", "19", "20"]
        )
        ax.set_xlim(-0.5, 8.5)
        ax.axvspan(6.5, 8.5, color="#edf2f6", zorder=-2)
        ax.set_xlabel("ULMShare mouse", labelpad=6)

    def intervals(a, metric, color, scale=1):
        movie(a)
        m, lo, hi = scale * np.array([r["delta"]["centered"][metric] for r in data]).T
        a.errorbar(
            range(9),
            m,
            yerr=[m - lo, hi - m],
            fmt="o",
            color=color,
            capsize=3,
            lw=1.5,
            ms=5,
        )
        a.axhline(0, lw=1, ls="--", color=navy)
        a.margins(y=0.13)

    data = [rows[str(k)] for k in TEST]
    fig, (a, b, c) = panels(
        [
            "A   Two known outgoing paths",
            "B   Association Brier score",
            "C   Correct returns at 10% false links",
        ]
    )
    err = np.mean([amb[str(k)]["uniform"] for k in TEST], axis=0)
    for k, col in [(0, slate), (2, orange), (4, teal)]:
        a.plot(
            SEPARATION,
            err[k],
            "-o",
            ms=4,
            lw=1.8,
            color=col,
            label=f"Anchor memory {MEMORY[k]:g}",
        )
    a.set_xlabel("Final separation (pixels)")
    a.set_ylabel("Minimum swap error")
    a.set_xticks([0, 1, 2, 4, 6, 8])
    a.set_ylim(0.01, 0.545)
    a.yaxis.set_major_formatter(mt.PercentFormatter(1, 0))
    a.legend(loc="lower left", fontsize=9, frameon=False)
    intervals(b, "brier", teal)
    b.set_ylabel("Joint − centered (lower is better)")
    intervals(c, "at10", navy, 100)
    c.set_ylabel("Joint − centered (percentage points)")
    fig.savefig(OUT / "residual_bridge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, (a, b, c) = panels(
        [
            "A   Field and association errors",
            "B   Calibration of selected identities",
            "C   Masked native IQ",
        ]
    )
    series = [
        ("acoustic", "Acoustic only", slate, "s"),
        ("center", "No residual", orange, "^"),
        ("joint", "Joint", teal, "o"),
        ("detached", "Detached", navy, "D"),
    ]
    mean = summarize(rows)["all"]
    for k, label, col, s in series:
        x, y = mean[k]["field"], mean[k]["brier"]
        a.plot(x, y, s, color=col, ms=7)
        right = x > 0.192
        offset = 9
        a.annotate(
            label,
            (x, y),
            xytext=((-7 if right else 7), offset),
            textcoords="offset points",
            ha="right" if right else "left",
            fontsize=9.7,
            color=col,
        )
    a.set(
        xlim=(0.171, 0.209),
        ylim=(0.772, 0.859),
        xlabel="Injected field NMSE",
        ylabel="Association Brier score",
    )
    b.plot([0, 1], [0, 1], "--", lw=1, color=slate)
    for k, label, col in [
        ("centered", "Centered", orange),
        ("joint", "Joint", teal),
        ("detached", "Detached", navy),
    ]:
        xy = np.mean([r["metrics"][k]["calibration"]["bins"] for r in data], axis=0)
        b.plot(*xy.T, "o-", lw=1.5, ms=4.2, color=col, label=label)
    b.set(
        xlabel="Assigned probability",
        ylabel="Observed frequency",
        xlim=(0.10, 0.76),
        ylim=(0.10, 0.76),
    )
    b.legend(loc="upper left", fontsize=9, frameon=False)
    movie(c)
    for k, label, col, off, s in [
        ("background", "Background", navy, -0.12, "s"),
        ("bridge", "Bridge", teal, 0.12, "o"),
    ]:
        m = [native_scores[str(i)]["nmse"] for i in TEST]
        c.plot(
            np.arange(9) + off,
            [v[k][0] / v["interpolation"][0] for v in m],
            s,
            ms=5,
            color=col,
            label=label,
        )
    c.axhline(1, lw=1, ls="--", color=slate)
    c.set_ylabel("Error relative to interpolation")
    c.set_ylim(0.72, 1.07)
    c.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    fig.savefig(OUT / "residual_controls.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(fits, penalties, amb, rows, native_scores, repeats):
    data = dict(
        identifiers={str(c): str(IDS.get(c, c)) for c in TEST},
        separation=SEPARATION,
        memory=MEMORY,
        ambiguity=amb,
        penalties=penalties,
        estimates=rows,
        native=native_scores,
        summary=summarize(rows),
        repeats=repeats,
    )
    for name, values in [("residual_bridge", data), ("residual_weights", fits)]:
        (OUT / f"{name}.json").write_text(
            json.dumps(values, allow_nan=False, separators=(",", ":")) + "\n"
        )
    figures(rows, amb, native_scores)


def acquire(root):
    from . import mouse_iq

    root.mkdir(exist_ok=True, parents=True)
    for code in (10, 11):
        file = root / f"iq{code}.npy"
        if not file.exists():
            np.save(file, mouse_iq.read(code, root))
    for code in TEST:
        if code in FRESH:
            orig = jb.pr.SIZES.copy()
            try:
                jb.pr.SIZES.update(FRESH)
                jb.pr.acquire(root, code)
            finally:
                jb.pr.SIZES.clear()
                jb.pr.SIZES.update(orig)
        else:
            jb.load_movie(root, code)


def main(root):
    import tempfile

    acquire(root)
    cfg = mb.fit(jb.pr.measured(root, 10))
    amb = {}
    for code in TEST:
        movie, model, _, adapted = prepare(root, code, cfg)
        amb[str(code)] = ambiguity(movie, model, adapted)
    train = dataset(root, 10, cfg, 3072, 103010)
    valid = dataset(root, 11, cfg, 256, 103011)
    fits = {k: fit(train, valid, k) for k in MODES}
    repeats = {}
    for seed in (9332, 9333):
        repeats[str(seed)] = {}
        for mode in ("detached", "joint"):
            result = fit(train, valid, mode, seed=seed)
            repeats[str(seed)][mode] = dict(
                epoch=result["epoch"], weights=result["weights"], test={}
            )
    del train
    rows, native_scores = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        fn = hb.compile_scores(folder)
        for code in [11, *TEST]:
            movie, model, test, adapted = prepare(root, code, cfg)
            seed = (103000 if code == 11 else 91000) + code
            obs, _ = sg.simulate(test, seed, 256)
            reference = jb.old_gate(fn, obs, adapted, 92000 + code, True)
            if code == 11:
                penalties = validation(fits, valid, reference)
                continue
            data = dataset(root, code, cfg, 256, seed)
            rows[str(code)] = evaluate(fits, data, reference, penalties)
            native_scores[str(code)] = native(
                restore(fits["joint"]), movie, model, adapted
            )
            for rep in repeats.values():
                for mode, v in rep.items():
                    v["test"][str(code)] = replicate(v, data, mode)
    for rep in repeats.values():
        for v in rep.values():
            del v["weights"]
    save(fits, penalties, amb, rows, native_scores, repeats)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
