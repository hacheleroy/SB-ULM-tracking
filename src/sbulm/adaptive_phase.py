"""Variable first returns. Learn when to trust anchored IQ on shared ULM fields."""

from copy import deepcopy
import json
import sys
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.stats import rankdata
import torch
from torch import nn
from .acoustic_bridge import measured, OUT

H = 6
S = np.arange(1, H + 1)


# Columns 0..m-1 are exclusive candidates. m and m+1 are private
# alternatives (right censored while present, or absent respectively).
@lru_cache(None)
def bits(m):
    a = np.arange(1 << m)
    b = 1 << np.arange(m)
    return torch.tensor(a[:, None] | b), torch.tensor((a[:, None] & b) == 0)


def partition(logits, tables=False):
    """Suffix sum over assignments given the bit mask already consumed."""
    b, n, d = logits.shape
    m = d - 2
    dest, free = bits(m)
    # Row scaling cancels in conditional draws. Use float64 for the products.
    a = logits.double()
    offset = a.logsumexp(-1)
    w = (a - offset[..., None]).exp()
    z = w.new_ones((b, 1 << m))
    suffix = [z]
    for i in reversed(range(n)):
        z = z * w[:, i, m:].sum(-1, keepdim=True) + (
            z[:, dest] * free * w[:, i, None, :m]
        ).sum(-1)
        if tables:
            suffix.append(z)
    if tables:
        return w, suffix[::-1]
    return z[:, 0].log() + offset.sum(1)


def nll(logits, y):
    return partition(logits) - logits.gather(-1, y[..., None]).double().sum((1, 2))


def marginal(a):
    t = torch.as_tensor(a).double().detach().requires_grad_()
    return torch.autograd.grad(partition(t).sum(), t)[0].numpy()


def sample(a, rng):
    """One exact joint draw per scene with no reused endpoints."""
    w, z = partition(torch.as_tensor(a), True)
    w = w.numpy()
    b, n, d = w.shape
    m = d - 2
    dest, free = [x.numpy() for x in bits(m)]
    ix = np.arange(b)
    mask = np.zeros(b, int)
    y = np.zeros((b, n), int)
    for i in range(n):
        v = z[i + 1].numpy()
        p = w[:, i] * v[ix, mask, None]
        p[:, :m] = w[:, i, :m] * free[mask] * v[ix[:, None], dest[mask]]
        c = p.cumsum(1)
        y[:, i] = (c <= rng.random((b, 1)) * c[:, -1:]).sum(-1)
        mask |= np.where(y[:, i] < m, 1 << y[:, i], 0)
    return y


def phase_pool(m):
    idx = np.stack([a[i : i + 10] for a in m["chains"] for i in range(len(a) - 9)])
    return np.angle(m["iq"][tuple(idx.transpose(2, 0, 1))])


def geometry(x, v, t, r):
    n = x.shape[1]
    u = t[:, None, :, None]
    err = r[:, None] - x[:, :, None] - v[:, :, None] * u
    g = 1.1 - (err**2).sum(-1) / (2 * (1.3 + 0.28 * u[..., 0]) ** 2)
    return np.concatenate(
        [g, np.broadcast_to(np.log([0.35, 0.65]), (*g.shape[:2], 2))], -1
    )


def paths(x, v, t, r, y, rng):
    """Conditional Gaussian bridges to the chosen event, diffusion if censored.
    Shape (scene, source, frame, coordinate). NaN outside the trajectory.
    """
    m = t.shape[1]
    o = np.arange(len(t))[:, None]
    j = np.minimum(y, m - 1)
    lag = np.where(y < m, t[o, j], H + 1)
    walk = 0.48 * rng.normal(size=(*y.shape, H, 2)).cumsum(2)
    dr = r[o, j] - x - walk[o, np.arange(y.shape[1]), lag.clip(max=H) - 1]
    slope = np.where((y < m)[..., None], dr / lag[..., None], v)
    pos = x[:, :, None] + S[:, None] * slope[:, :, None] + walk
    return np.where(
        ((S <= lag[..., None]) & (y[..., None] != m + 1))[..., None], pos, np.nan
    )


def stamp(field, template, loc, amp):
    """Add all complex returns into the same sampled frame before probing it."""
    b, k, h = np.where(np.isfinite(loc[..., 0]) & (amp != 0))
    p = loc[b, k, h] + field.shape[-1] // 2
    base = np.rint(p).astype(int)
    z, x = base.T
    dz, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    zz = z[:, None] + dz
    xx = x[:, None] + dx
    val = map_coordinates(
        template, [4 + zz - p[:, 0, None], 4 + xx - p[:, 1, None]], order=1
    )
    inside = (zz >= 0) & (xx >= 0) & (zz < field.shape[-1]) & (xx < field.shape[-1])
    np.add.at(
        field,
        (
            np.broadcast_to(b[:, None], zz.shape)[inside],
            np.broadcast_to(h[:, None], zz.shape)[inside],
            zz[inside],
            xx[inside],
        ),
        (amp[b, k, h, None] * val)[inside],
    )


def scenes(m, pool, b, n, mode, rng, frames=(0, 96)):
    """Generate observations separately from labels. Source prefixes are given."""
    phi = rng.uniform(-np.pi, np.pi, (b, n))
    x = 4 * np.stack([np.cos(phi), np.sin(phi)], -1)
    v = -0.24 * x + rng.normal(0, 0.27, x.shape)
    t = rng.integers(2, H + 1, (b, n))
    r = rng.uniform(-4, 4, x.shape)
    y = sample(geometry(x, v, t, r), rng)
    pref = rng.random((b, n)) < 0.5
    ok = pref ^ (rng.random((b, n)) < 0.10)
    if mode != "mixed":
        pref[:] = mode in ("coherent", "break")
        ok[:] = mode == "coherent"
    phase = pool[rng.integers(len(pool), size=(b, n))]
    rand = rng.uniform(-np.pi, np.pi, phase.shape)
    use = np.where(np.arange(10) < 4, pref[..., None], ok[..., None])
    # Both segments share the observed time-zero reference.
    phase = np.where(use, phase - phase[..., 3:4], rand - rand[..., 3:4]) + rng.uniform(
        -np.pi, np.pi, (b, n, 1)
    )
    prefix = np.exp(1j * phase[..., :4])
    pos = paths(x, v, t, r, y, rng)
    start = rng.integers(frames[0], frames[1] - H + 1, b)
    z, x0 = rng.integers(14, 186, (2, b, 1, 1, 1))
    field = m["iq"][
        start[:, None, None, None] + S[:, None, None] - 1,
        z + np.arange(-12, 13)[:, None],
        x0 + np.arange(-12, 13),
    ].copy()
    # Decoys have the same bright-endpoint amplitude law.
    bright = rng.uniform(4, 6, (b, n))
    o = np.arange(b)[:, None]
    j = y.clip(max=n - 1)
    end = (y < n)[..., None] & (S == t[o, j, None])
    a = np.where(end, bright[o, j, None], rng.uniform(0.6, 2.0, (b, n, 1)))
    stamp(field, m["psf"], pos, a * np.exp(1j * phase[..., 4:]))
    unused = ~(y[:, :, None] == np.arange(n)).any(1)
    births = unused[..., None] & (S == t[..., None])
    stamp(
        field,
        m["psf"],
        np.broadcast_to(r[:, :, None], pos.shape),
        births * bright[..., None] * np.exp(1j * rand[..., :H]),
    )
    return (x, v, t, r, prefix, field), y, ok


def history(prefix):
    q = prefix / np.maximum(abs(prefix), 1e-8)
    d = q[..., 1:] * q[..., :-1].conj()
    return np.stack(
        [
            abs(q.mean(-1)),
            d.real.mean(-1),
            abs(d.mean(-1)),
            d.real.min(-1),
            (q[..., 0] * q[..., -1].conj()).real,
        ],
        -1,
    )


def observe(x, v, t, r, prefix, field):
    """Probe every candidate, including the extrapolated censored path.
    Neither the true event time nor the phase regime enters this function.
    """
    b, n = x.shape[:2]
    base = geometry(x, v, t, r)
    slopes = (r[:, None] - x[:, :, None]) / t[:, None, :, None]
    slopes = np.concatenate([slopes, v[:, :, None]], 2)
    loc = x[:, :, None, None] + slopes[:, :, :, None] * S[:, None]
    j = np.arange(b)[:, None, None, None] * H + S - 1
    iq = map_coordinates(
        field.reshape(-1, *field.shape[-2:]),
        [
            np.broadcast_to(j, loc.shape[:-1]),
            field.shape[-1] // 2 + loc[..., 0],
            field.shape[-1] // 2 + loc[..., 1],
        ],
        order=1,
    )
    iq = iq * prefix[:, :, None, 3:4].conj()
    lag = np.concatenate([t, np.full((b, 1), H + 1)], -1)[:, None, :, None]
    inside = S < lag
    end = S == lag
    iq = np.where(inside | end, iq, 0)

    def summary(a):
        return [
            (a * inside).sum(-1, keepdims=True) / (lag - 1),
            (a * end).sum(-1, keepdims=True),
        ]

    envelope = np.log1p(abs(iq))
    anchored = iq / (1 + abs(iq))
    env = np.concatenate(
        [
            envelope,
            *summary(envelope),
            np.broadcast_to(lag / H, (*slopes.shape[:3], 1)),
            np.broadcast_to((lag > H), (*slopes.shape[:3], 1)),
        ],
        -1,
    )
    ph = np.concatenate(
        [anchored.real, *summary(anchored.real), *summary(abs(anchored.imag))], -1
    )
    return tuple(
        torch.tensor(a, dtype=torch.float32) for a in (base, env, ph, history(prefix))
    )


def net(d):
    return nn.Sequential(
        nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def models():
    m = nn.ModuleDict(
        dict(
            envelope=net(10),
            phase=net(20),
            augmented=net(25),
            gate=net(5),
            recheck=net(14),
        )
    )

    m["matched"] = deepcopy(m["augmented"])
    return m


def heads(model, inputs):
    base, e, q, h = inputs

    def score(name, k):
        f = model[name](k).squeeze(-1)
        return torch.cat([f, torch.zeros_like(f[..., :1])], -1)

    u = score("envelope", e)
    a = score("phase", torch.cat([e, q], -1))
    w = model["gate"](h).sigmoid()
    aug = score(
        "augmented", torch.cat([e, q, h[:, :, None].expand(*e.shape[:-1], 5)], -1)
    )
    # Reassess the prefix using plausible continuations in this same field.
    # Row-wise evidence and a scene summary allow common phase failures.
    evidence = a - u
    ref = (base + u).softmax(-1)
    summary = torch.stack(
        [
            (ref * evidence).sum(-1),
            evidence.amax(-1),
            (base + a).logsumexp(-1) - (base + u).logsumexp(-1),
            (ref * evidence.square()).sum(-1).sqrt(),
        ],
        -1,
    )
    local = torch.cat([summary, w], -1)
    context = local.mean(1, keepdim=True).expand_as(local)
    features = torch.cat([h, summary, context], -1).detach()
    g = model["recheck"](features).sigmoid()
    return dict(
        revised=base + u + g * evidence,
        position=base,
        envelope=base + u,
        phase=base + a,
        augmented=base + aug,
        matched=base
        + score(
            "matched", torch.cat([e, q, h[:, :, None].expand(*e.shape[:-1], 5)], -1)
        ),
        adaptive=base + u + w * (a - u),
    ), (w.squeeze(-1), g.squeeze(-1))


def train(m, pool, steps=700):
    rng = np.random.default_rng(8731)
    model = models()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for k in range(steps):
        n = 3 + k % 3
        mode = "coherent" if k % 2 else "mixed"
        obs, y, ok = scenes(m, pool, 32, n, mode, rng, (0, 64))
        pred, (g, _) = heads(model, observe(*obs))
        if mode == "mixed":
            loss = nn.functional.binary_cross_entropy(g, torch.tensor(ok).float())
            keys = ["envelope", "augmented"]
        else:
            loss = 0.0
            keys = ["phase"]
        for key in keys:
            loss = loss + nll(pred[key], torch.tensor(y)).mean() / n
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % 200 == 0:
            print(k, loss.item(), flush=True)
    # Second-stage gate. Train only on new mouse-10 scenes.
    model["matched"].load_state_dict(model["augmented"].state_dict())
    opt = torch.optim.AdamW(
        [*model["recheck"].parameters(), *model["matched"].parameters()], lr=0.006
    )
    modes = ["mixed"] * 5 + ["coherent", "break", "scrambled"]
    for k in range(480):
        n = 3 + k % 3
        obs, y, ok = scenes(m, pool, 32, n, modes[k % 8], rng, (0, 64))
        pred, (_, g) = heads(model, observe(*obs))
        loss = (
            nn.functional.binary_cross_entropy(g, torch.tensor(ok).float())
            + nll(pred["matched"], torch.tensor(y)).mean() / n
            + nll(pred["revised"], torch.tensor(y)).mean() / n
        )
        model.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def pack(m, pool, b, n, mode, seed, model, frames=(0, 96)):
    obs, y, ok = scenes(m, pool, b, n, mode, np.random.default_rng(seed), frames)
    with torch.no_grad():
        pred, g = heads(model, observe(*obs))
        pred["oracle"] = torch.where(
            torch.tensor(ok[..., None]), pred["phase"], pred["envelope"]
        )
    return pred, tuple(i.numpy() for i in g), ok, y, obs[2]


def calibrate(m, pool, model):
    pred, _, _, y, _ = pack(m, pool, 512, 5, "mixed", 8842, model, (64, 96))
    y = torch.tensor(y)
    return {
        key: (
            float(
                minimize_scalar(
                    lambda scale: nll(a.double() * scale, y).mean().item(),
                    bounds=(0.2, 2),
                    method="bounded",
                ).x
            )
            if key != "position"
            else 1.0
        )
        for key, a in pred.items()
    }


def reliability(p, y):
    bins = np.array_split(np.argsort(p.ravel()), 10)
    xy = np.array([[p.ravel()[i].mean(), y.ravel()[i].mean()] for i in bins])
    return dict(
        brier=float(np.mean((p - y) ** 2)),
        ece=float(abs(np.diff(xy)).mean()),
        bins=xy.tolist(),
    )


def gate_metrics(g, ok):
    d = reliability(g, ok)
    a = ok.sum()
    if 0 < a < ok.size:
        d["auc"] = float(
            (rankdata(g).reshape(g.shape)[ok].sum() - a * (a + 1) / 2)
            / (a * (ok.size - a))
        )
    d["mean"] = float(g.mean())
    return d


def decide(p):
    """Bayes action for number of correctly classified sources, with exclusion."""
    n = p.shape[1]
    out = []
    for q in p:
        private = q[:, n:].max(1)
        w = np.column_stack([q[:, :n], np.tile(private[:, None], (1, n))])
        j = linear_sum_assignment(w, maximize=True)[1]
        out.append(np.where(j < n, j, n + q[:, n:].argmax(1)))
    return np.array(out)


def evaluate(a, y, t):
    b, n = y.shape
    p = marginal(a)
    pick = decide(p)
    eq = pick == y
    link = y < n
    # Slot zero is no return, remaining slots 1..5 are missed frame counts.
    slot = np.concatenate([t - 1, np.zeros((b, 2), int)], 1)
    g = slot[np.arange(b)[:, None], y]
    gaps = (p[..., None] * (slot[:, None, :, None] == np.arange(H))).sum(2)
    truth = g[..., None] == np.arange(H)
    acc = (eq & link).sum(1)
    denom = link.sum(1)
    top = np.take_along_axis(p, pick[..., None], -1)[..., 0]
    v = nll(a, torch.tensor(y)).numpy() / n
    # Retrospective ranking diagnostic with the false-link rate fixed at 10%.
    best = p[:, :, :n].max(2)
    order = np.argsort(-best.ravel())
    fp = (~link).ravel()[order].cumsum() / (~link).sum()
    tp = (p[:, :, :n].argmax(2) == y).ravel()[order].cumsum() / link.sum()
    # Strictly above 1/2 is automatically conflict free by exclusion.
    trust = best > 0.5
    hit = (p[:, :, :n].argmax(2) == y) & trust
    result = dict(
        trusted=int(trust.sum()),
        trusted_correct=int(hit.sum()),
        trusted_false_link=trust[~link].mean(),
        link_at_10pct=np.interp(0.1, fp, tp),
        joint_nll_per_source=v.mean(),
        identity=acc.sum() / denom.sum(),
        exact_scene=eq.all(1).mean(),
        correct=eq.mean(),
        false_link=(pick[~link] < n).mean(),
        by_misses=[eq[g == j].mean() for j in range(1, H)],
        return_time_accuracy=(gaps.argmax(2)[link] == g[link]).mean(),
        gap_brier=((gaps - truth) ** 2).sum(2).mean(),
        presence=reliability(1 - p[..., -1], y != n + 1),
        return_event=reliability(p[..., :n].sum(2), link),
        selected=reliability(top, eq),
    )
    return result, np.column_stack([acc, denom, v, eq.sum(1)])


def benchmark(m, pool, n, mode, seed, model, scale, b=512):
    pred, g, ok, y, t = pack(m, pool, b, n, mode, seed, model)
    results = dict(
        gate=gate_metrics(g[0], ok),
        updated_gate=gate_metrics(g[1], ok),
        counts=np.bincount(
            np.where(y < n, t[np.arange(b)[:, None], y.clip(max=n - 1)] - 1, 0).ravel(),
            minlength=H,
        ).tolist(),
        censored=int((y == n).sum()),
        absent=int((y > n).sum()),
    )
    raw = {}
    for key, a in pred.items():
        results[key], raw[key] = evaluate(a.double() * scale[key], y, t)
    boot = np.random.default_rng(seed + 99).integers(b, size=(2000, b))
    for key, u in raw.items():
        if key == "revised":
            continue
        d = raw["revised"] - u
        result = results[key]
        for tag, num, den in [
            ("identity", d[:, 0], u[:, 1]),
            ("nll", d[:, 2], np.ones(b)),
            ("correct", d[:, 3], np.full(b, n)),
        ]:
            result["revised_minus_this_" + tag] = [
                num.sum() / den.sum(),
                *np.quantile(num[boot].sum(1) / den[boot].sum(1), [0.025, 0.975]),
            ]
    print(
        seed,
        mode,
        n,
        [
            (
                k,
                round(results[k]["identity"] * 100, 1),
                round(results[k]["joint_nll_per_source"], 3),
            )
            for k in pred
        ],
        flush=True,
    )
    return results


def native(m, model, scale):
    """Mask coordinates within simultaneous native, isolated envelope tracklets.
    Retain the acoustic data. All tracklets return by construction.
    """
    iq = m["iq"]
    rng = np.random.default_rng(9987)
    rows = []
    for frame in range(3, len(iq) - H):
        tracks = [
            a[frame - a[0, 0] - 3 : frame - a[0, 0] + H + 1]
            for a in m["chains"]
            if a[0, 0] <= frame - 3 and a[-1, 0] >= frame + 2
        ]
        if len(tracks) < 2:
            continue
        tracks = [tracks[j] for j in rng.permutation(len(tracks))[:8]]
        n = len(tracks)
        past = np.stack([a[:4] for a in tracks])
        t = np.array([rng.integers(2, len(a) - 3) for a in tracks])
        r = np.stack([a[3 + k, 1:] for a, k in zip(tracks, t)])
        v = (past[:, 3, 1:] - past[:, 0, 1:]) / 3
        z = iq[tuple(past.transpose(2, 0, 1))]
        j = rng.permutation(n)
        obs = (
            past[:, 3, 1:] - 100,
            v,
            t[j],
            r[j] - 100,
            z / abs(z),
            iq[frame + 1 : frame + 1 + H],
        )
        with torch.no_grad():
            pred, (_, g) = heads(model, observe(*(a[None] for a in obs)))
        y = np.argsort(j)
        row = dict(frame=frame, n=n, mean_gate=g.mean().item(), misses=(t - 1).tolist())
        for key in ["position", "envelope", "augmented", "matched", "revised"]:
            a = pred[key].double() * scale[key]
            p = marginal(a)
            choice = decide(p)[0]
            # Conditioning on every source returning removes both private slots.
            a[:, :, n:] = -1000.0
            forced = decide(marginal(a))[0]
            row[key] = dict(
                correct=int((choice == y).sum()),
                unlinked=int((choice >= n).sum()),
                forced=int((forced == y).sum()),
            )
        rows.append(row)
    return rows


def run(root):
    torch.set_num_threads(1)
    torch.manual_seed(844)
    m = measured(root, 10)
    pool = phase_pool(m)
    model = train(m, pool)
    scale = calibrate(m, pool, model)
    print(scale, flush=True)
    data = dict(
        inverse_temperatures=scale,
        weights={k: v.tolist() for k, v in model.state_dict().items()},
        training_windows=len(pool),
        test={},
    )
    for j in [11, 12]:
        m = measured(root, j)
        pool = phase_pool(m)
        d = dict(phase_windows=len(pool), native=native(m, model, scale))
        for k, mode in enumerate(["mixed", "coherent", "scrambled", "break"]):
            for n in ([4, 6, 8] if k == 0 else [8]):
                d[f"{mode}{n}"] = benchmark(
                    m, pool, n, mode, j * 10000 + n * 10 + 7, model, scale
                )
        data["test"][str(j)] = d
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "adaptive_phase.json").write_text(json.dumps(data, allow_nan=False))
    return data


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    groups = list(data["test"].values())

    def mean(k, m, q="identity"):
        return np.mean([d[k][m][q] for d in groups])

    methods = [
        ("envelope", "Envelope", "#5e7086"),
        ("phase", "Fixed IQ", "#b75126"),
        ("adaptive", "History gate", "#8e62aa"),
        ("revised", "Updated gate", "#007d78"),
    ]
    for i, (m, label, col) in enumerate(methods):
        ax[0].plot(
            [4, 6, 8],
            [mean("mixed" + str(n), m) for n in (4, 6, 8)],
            color=col,
            marker="o",
            lw=2,
            label=label,
        )
        ax[1].bar(
            np.arange(3) + 0.19 * (i - 1.5),
            [mean(k + "8", m) for k in ("coherent", "scrambled", "break")],
            width=0.17,
            color=col,
        )
        ax[2].plot(
            range(1, 6),
            np.mean([d["mixed8"][m]["by_misses"] for d in groups], 0),
            color=col,
            lw=2,
            marker="o",
        )
    for a, title in zip(
        ax,
        [
            "A    Mixed reliability",
            "B    Phase changes  ·  8 sources",
            "C    Gap length  ·  8 sources",
        ],
    ):
        a.set_title(
            title, loc="left", fontsize=11, fontweight="bold", pad=12, color="#173455"
        )
        a.set_ylim(0, 0.55)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.tick_params(length=0, pad=6, labelsize=9)
        a.spines[:].set_visible(False)
        a.grid(axis="y", color="#dce4ec")
        a.set_axisbelow(True)
    ax[0].set_ylabel("Correct identity among returns")
    ax[0].set_xticks([4, 6, 8])
    ax[0].set_xlabel("Simultaneous sources")
    ax[1].set_xticks(range(3), ["Empirical", "Random", "Abrupt loss"])
    ax[2].set_xticks(range(1, 6))
    ax[2].set_xlabel("Missed frames")
    fig.legend(
        *ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.subplots_adjust(left=0.065, bottom=0.26, top=0.88, right=0.99, wspace=0.27)
    fig.savefig(OUT / "adaptive_phase.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(run(Path(sys.argv[1])))
