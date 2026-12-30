"""Anchored IQ mixtures and a conditional trajectory bridge on ULMShare backgrounds."""

import sys
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, map_coordinates
from scipy.spatial.distance import cdist
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
import torch
from torch import nn
from .visibility import OUT, bridge_kernel, transition, first_law, equivalent_chains


def measured(root, mouse):
    raw = np.load(root / f"iq{mouse}.npy")
    a = raw.reshape(-1, raw.shape[-1])
    v = np.linalg.eigh(a.conj().T @ a)[1][:, -3:]
    iq = (a - a @ v @ v.conj().T).reshape(raw.shape)
    floor = np.median(abs(iq), axis=(1, 2))
    q = np.moveaxis(iq / np.maximum(floor[:, None, None], 1e-8), 2, 0)
    # Envelope-only isolated chains. Do not use phase for pairing.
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
                j = ids[match[0]]
            else:
                j = len(traces)
                traces.append([])
            traces[j].append((t, *pt))
            nxt.append(j)
        prev, ids = p, nxt
    chains = [np.array(s) for s in traces if len(s) >= 5]
    t, z, x = np.vstack(chains).T
    dz, dx = np.mgrid[-4:5, -4:5]
    cut = (
        q[t[:, None, None], z[:, None, None] + dz, x[:, None, None] + dx]
        / q[t, z, x, None, None]
    )
    psf = np.median(cut.real, 0) + 1j * np.median(cut.imag, 0)
    snippets = np.stack(
        [chain[i : i + 5] for chain in chains for i in range(len(chain) - 4)]
    )
    phase = np.angle(q[tuple(snippets.transpose(2, 0, 1))])
    # Alternative renderer. Retain the whole measured 9x9 crop at each step.
    ts, zs, xs = snippets.transpose(2, 0, 1)
    crops = q[ts[..., None, None], zs[..., None, None] + dz, xs[..., None, None] + dx]
    norm = q[ts[:, 0], zs[:, 0], xs[:, 0]]
    crops = crops[:, 1:4] / norm[:, None, None, None]
    return dict(
        iq=q.astype("complex64"),
        psf=psf,
        inc=phase[:, 1:4] - phase[:, :1],
        crops=crops,
        chains=chains,
        snippets=snippets,
    )


# Presence and visibility during the first two consecutive misses.
BINS = np.array([-2.0, -1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0, 3.0])


def anchors(m, n, rng):
    # A is absence of the injected target. Native echoes stay in both arms.
    t = rng.integers(0, 95, n)
    z, x = rng.integers(14, 186, (2, n))
    ref = rng.uniform(-np.pi, np.pi, n)
    iq = m["iq"][t[:, None] + np.arange(2), z[:, None], x[:, None]] * np.exp(
        -1j * ref[:, None]
    )
    inc = m["inc"][rng.integers(len(m["inc"]), size=n), :2]
    dz, dx = rng.normal(size=(2, n, 2)) * np.array([0.50, 0.80])
    response = map_coordinates(m["psf"], [4 - dz, 4 - dx], order=1)
    weak = rng.uniform(0.6, 2.0, (n, 1)) * response * np.exp(1j * inc)
    return np.stack([iq, iq + weak], axis=1)


def histograms(z):
    h = np.empty((2, 2, len(BINS) + 1))
    for k in range(2):
        for state in range(2):
            probe = z[:, state, k]
            # Condition the local probe on falling below four depth medians.
            probe = probe[abs(probe) < 4]
            h[k, state] = (
                np.bincount(np.searchsorted(BINS, probe.real), minlength=h.shape[2])
                + 0.5
            )
    return h / h.sum(-1, keepdims=True)


def mixture_weight(counts, f):
    # Concave multinomial likelihood, with optima allowed on the boundary.
    a, m = f
    if np.allclose(a, m):
        raise ValueError("indistinguishable anchors")
    lo, hi = np.zeros(len(counts)), np.ones(len(counts))
    for _ in range(40):
        w = (lo + hi) / 2
        score = (counts * (m - a) / (a + w[:, None] * (m - a))).sum(1)
        lo = np.where(score > 0, w, lo)
        hi = np.where(score > 0, hi, w)
    return (lo + hi) / 2


def inverse(q, rho, u, v):
    # u and v are joint probabilities of still being present after 1,2 misses.
    d, a, b = q[:3]
    if not (
        0 <= rho < 1
        and 0 <= d < 1
        and a >= 0
        and b > 0
        and 0 < v <= u - a + 1e-12
        and u <= 1 - d + 1e-12
        and b <= v * (1 - rho) + 1e-12
    ):
        raise ValueError("incompatible anchors")
    return np.array(
        [
            [d, u, 0, 1 - d - u],
            [a / u, 0, v / u, 1 - (a + v) / u],
            [b / v, 0, rho, 1 - rho - b / v],
            [0, 0, 0, 1.0],
        ]
    )


def mixture_test(m, train, mouse):
    # Known timing law isolates the contribution of the acoustic measurement.
    T = transition([0.76, 0.66, 0.77], [0.36, 0.41, 0.38])
    q = first_law(T, 4)
    rng = np.random.default_rng(83000 + mouse)
    z = anchors(m, 40000, rng)
    f = histograms(z)
    rows = []
    recovery = []
    for tag, M in zip(
        ["early", "middle", "late"],
        [equivalent_chains(T)[0], T, equivalent_chains(T)[1]],
    ):
        u = M[0, 1]
        estimates = []
        for k, mass in enumerate([u, u * M[1, 2]]):
            w = mass / (1 - q[: k + 1].sum())
            # 100 independent resamples conditional on the empirical emission law.
            pr = (1 - w) * f[k, 0] + w * f[k, 1]
            c = rng.multinomial(1000, pr, size=100)
            h = mixture_weight(c, train[k])
            estimates.append(h * (1 - q[: k + 1].sum()))
            rows.append(
                dict(
                    chain=tag,
                    miss=k + 1,
                    truth=float(w),
                    estimated=float(h.mean()),
                    mae=float(abs(h - w).mean()),
                    oracle_anchor_mae=float(abs(mixture_weight(c, f[k]) - w).mean()),
                    information=float(np.sum((f[k, 1] - f[k, 0]) ** 2 / pr)),
                )
            )
        # Project onto the admissible triangle v >= b/(1-rho), u >= a+v, u <= 1-d.
        # Ordered clipping is deterministic and is not a joint likelihood fit.
        rho = q[3] / q[2]
        U, V = estimates
        lo = q[2] / (1 - rho)
        Uc = np.clip(U, q[1] + lo, 1 - q[0])
        Vc = np.clip(V, lo, Uc - q[1])
        fitted = np.array([inverse(q, rho, u0, v0) for u0, v0 in zip(Uc, Vc)])
        ref = 1 - np.linalg.matrix_power(M, 8)[0, 3]
        val = 1 - np.linalg.matrix_power(fitted, 8)[:, 0, 3]
        recovery.append(
            dict(
                chain=tag,
                T=M.tolist(),
                mean_fit=fitted.mean(0).tolist(),
                clipped=int(np.sum((U != Uc) | (V != Vc))),
                survival8=ref,
                mean8=val.mean(),
                mae8=np.mean(abs(ref - val)),
            )
        )
    return dict(
        rows=rows,
        recovery=recovery,
        emissions=f.tolist(),
        mae=np.mean([v["mae"] for v in rows]),
        tv=(0.5 * np.abs(f[:, 0] - f[:, 1]).sum(1)).tolist(),
    )


# Two observed sources. Codes 0 = absent, 1 = weak without an endpoint,
# 2 and 3 = weak then linked to the indicated detection. No shared destinations.
STATES = np.array(
    [(a, b) for a in range(4) for b in range(4) if not (a == b and a >= 2)]
)
ACTIONS = np.maximum(0, STATES - 1)
ACTIVE = STATES > 0
TARGET = np.maximum(0, STATES - 1)
TIMES = np.arange(1, 4)[:, None] / 4
L = np.linalg.cholesky(bridge_kernel(4))
SIDE = 17


def prior(pred, end):
    dist = ((pred[:, :, None, :] - end[:, None, :, :]) ** 2).sum(-1)
    edges = 0.62 - dist / (2 * 2.7**2)
    extra = np.broadcast_to(np.array([0.0, -0.65]), (*pred.shape[:2], 2))
    s = np.concatenate([extra, edges], axis=2)
    return softmax(s[:, 0, STATES[:, 0]] + s[:, 1, STATES[:, 1]], axis=1)


def geometry(b, rng):
    def pair():
        theta = rng.uniform(-np.pi, np.pi, (b, 1))
        v = rng.uniform(1.35, 2.4, (b, 1)) * np.column_stack(
            [np.cos(theta), np.sin(theta)]
        )
        return np.stack([v, -v], axis=1) + rng.normal(0, 0.35, (b, 1, 2))

    start = pair()
    end = pair()
    pred = -0.5 * start + rng.normal(0, 1.0, (b, 2, 2))
    return start, pred, end


def bank(geom, k, rng):
    start, pred, end = geom
    b = len(start)
    free = pred[:, None, :, None, :] + rng.normal(0, 1.4, (b, k, 2, 1, 2))
    goals = np.concatenate(
        [free, np.broadcast_to(end[:, None, None], (b, k, 2, 2, 2))], axis=3
    )
    eps = 0.58 * (L @ rng.normal(size=(b, k, 2, 1, 3, 2)))
    return (
        start[:, None, :, None, None] * (1 - TIMES) + goals[..., None, :] * TIMES + eps
    ).astype("f")


def sample_prior(p, rng):
    return np.minimum(p.shape[1] - 1, (rng.random((len(p), 1)) > p.cumsum(1)).sum(1))


def inject(m, paths, idx, phase, rng, snr=1.0, decohere=False):
    b = len(idx)
    # Fetch measured backgrounds and independent measured phase increments.
    t = rng.integers(*m.get("interval", (0, 94)), size=b)
    z, x = rng.integers(18, 182, (2, b))
    zz, xx = np.mgrid[-8:9, -8:9]
    y = m["iq"][
        t[:, None, None, None] + np.arange(3)[None, :, None, None],
        z[:, None, None, None] + zz,
        x[:, None, None, None] + xx,
    ].copy()
    donor = rng.integers(len(m["inc"]), size=(b, 2))
    inc = m["inc"][donor]
    # A separate stream keeps the scenes paired when scrambling phase.
    scrambled = np.random.Generator(rng.bit_generator.jumped()).uniform(
        -np.pi, np.pi, (b, 2, 3)
    )
    inc = np.where(np.asarray(decohere).reshape(-1, 1, 1), scrambled, inc)
    snr = np.asarray(snr).reshape(-1, 1, 1)
    amp = rng.uniform(0.6, 2.0, (b, 2, 1)) * snr
    echo = amp * np.exp(1j * (inc + phase[:, :, None] + rng.normal(0, 0.20, (b, 2, 1))))
    for a in range(2):
        pos = paths[np.arange(b), a, ACTIONS[idx, a]]
        dz = 4 + zz - pos[:, :, 0, None, None]
        dx = 4 + xx - pos[:, :, 1, None, None]
        q = map_coordinates(m["psf"], [dz, dx], order=1)
        if m.get("patches", False):
            # Real snippets already contain the donor's phase increments.
            pix = m["crops"][donor[:, a]].reshape(-1, 9, 9)
            ix = np.broadcast_to(np.arange(3 * b)[:, None, None], (3 * b, SIDE, SIDE))
            q = map_coordinates(
                pix, [ix, dz.reshape(ix.shape), dx.reshape(ix.shape)], order=1
            ).reshape(y.shape)
            q *= np.exp(-1j * inc[:, a, :, None, None])
        y += (echo[:, a] * ACTIVE[idx, a, None])[:, :, None, None] * q
    return y


def probes(y, phase, paths):
    # Bilinear interpolation of magnitude before any access to phase.
    b, k = paths.shape[:2]
    grid = (
        torch.from_numpy(paths)
        .permute(0, 4, 1, 2, 3, 5)
        .reshape(b * 3, -1, 1, 2)
        .flip(-1)
        / 8
    )
    movie = torch.Tensor(np.stack([np.abs(y), y.real, y.imag], 2)).reshape(
        b * 3, 3, SIDE, SIDE
    )
    val = nn.functional.grid_sample(movie, grid, align_corners=True)
    env, re, im = val.view(b, 3, 3, k, 2, 3).permute(2, 0, 3, 4, 5, 1).numpy()
    rel = (re + 1j * im) * np.exp(-1j * phase[:, None, :, None, None])
    return np.concatenate(
        [np.log1p(env), np.arcsinh(rel.real), np.arcsinh(rel.imag)], -1
    ).astype("f")


def batch(m, b, k, rng, training=False, snr=1.0, decohere=False):
    geom = geometry(b, rng)
    prob = prior(*geom[1:])
    idx = sample_prior(prob, rng)
    phase = rng.uniform(-np.pi, np.pi, (b, 2))
    paths = bank(geom, k, rng)
    # Training positives are uniform on the proposal bank. Tests are off-grid.
    which = rng.integers(k, size=b)
    actual = paths[np.arange(b), which] if training else bank(geom, 1, rng)[:, 0]
    y = inject(m, actual, idx, phase, rng, snr, decohere)
    return (
        torch.Tensor(np.log(prob)),
        torch.from_numpy(probes(y, phase, paths)),
        torch.as_tensor(idx * k + which if training else idx),
        torch.from_numpy(paths),
        torch.from_numpy(actual),
    )


class Ratio(nn.Module):
    """Permutation-invariant conditional log likelihood relative to no source."""

    def __init__(self, width=9):
        super().__init__()
        self.width = width
        self.encode = nn.Sequential(
            nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU()
        )
        self.one = nn.Linear(12, 1)
        self.pair = nn.Sequential(nn.Linear(13, 16), nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("mask", torch.Tensor(ACTIVE))
        self.register_buffer("action", torch.tensor(ACTIONS))

    def forward(self, x):
        emb = self.encode(x[..., : self.width])
        a = emb[:, :, 0, self.action[:, 0]] * self.mask[:, 0, None]
        b = emb[:, :, 1, self.action[:, 1]] * self.mask[:, 1, None]
        count = self.mask.sum(1)
        score = self.one(a + b).squeeze(-1) + self.pair(
            torch.cat([a + b, count.expand(*a.shape[:-1]).unsqueeze(-1)], -1)
        ).squeeze(-1)
        return (score - score[:, :, :1]).transpose(1, 2)


def train(m):
    m = dict(m, interval=(0, 62))
    rng = np.random.default_rng(830)
    torch.manual_seed(830)
    nets = {n: Ratio(d) for n, d in [("Envelope", 3), ("IQ", 9)]}
    optim = torch.optim.AdamW(
        [p for net in nets.values() for p in net.parameters()], lr=0.007
    )
    logs = []
    for step in range(520):
        logp, x, target, _, _ = batch(m, 64, 5, rng, training=True)
        losses = [
            nn.functional.cross_entropy((net(x) + logp[:, :, None]).flatten(1), target)
            for net in nets.values()
        ]
        optim.zero_grad()
        sum(losses).backward()
        optim.step()
        if step % 40 == 0:
            logs.append([step] + [v.item() for v in losses])
    # Exploratory robustness check after observing the initial phase failure.
    robust = Ratio()
    opt = torch.optim.AdamW(robust.parameters(), lr=0.007)
    for step in range(520):
        amp = rng.choice([0.5, 1.0], 64, p=[0.3, 0.7])
        lp, x, y, _, _ = batch(m, 64, 5, rng, True, amp, rng.random(64) < 0.35)
        loss = nn.functional.cross_entropy((robust(x) + lp[:, :, None]).flatten(1), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    nets["Augmented"] = robust
    return {n: model.eval() for n, model in nets.items()}, logs


def posterior(logp, scores, temp=1.0):
    return torch.softmax((logp[:, :, None] + scores / temp).flatten(1), 1).view_as(
        scores
    )


@torch.no_grad()
def calibrate(m, nets):
    m = dict(m, interval=(64, 94))
    rng = np.random.default_rng(831)
    batches = [batch(m, 64, 16, rng) for _ in range(16)]
    temp = {}
    for name, model in nets.items():
        if name == "Augmented":
            batches = [
                batch(
                    m,
                    64,
                    16,
                    rng,
                    False,
                    rng.choice([0.5, 1.0], 64, p=[0.3, 0.7]),
                    rng.random(64) < 0.35,
                )
                for _ in range(16)
            ]
        y = torch.cat([a[2] for a in batches])
        z = torch.cat([model(a[1]) for a in batches])
        p = torch.cat([a[0] for a in batches])

        def loss(t):
            q = posterior(p, z, t).sum(2)
            return -float(q[torch.arange(len(y)), y].log().mean())

        temp[name] = float(
            minimize_scalar(loss, bounds=(0.25, 4.0), method="bounded").x
        )
    return temp


def draw(post, paths, rng, draws=1):
    """Joint draws, with NaN coordinates for physically absent sources."""
    b, z, k = post.shape
    if not np.allclose(post.sum((1, 2)), 1) or np.any(post < 0):
        raise ValueError("bad posterior")
    cdf = np.cumsum(post.reshape(b, -1), axis=1)
    pick = np.array(
        [np.searchsorted(row, rng.random(draws)).clip(max=z * k - 1) for row in cdf]
    )
    state = pick // k
    xy = paths[
        np.arange(b)[:, None, None],
        (pick % k)[:, :, None],
        np.arange(2),
        ACTIONS[state],
    ]
    return STATES[state], np.where(ACTIVE[state][..., None, None], xy, np.nan)


def calibration(p, y):
    # Equal count bins, always returning mean probability and event rate.
    p, y = p.ravel(), y.ravel()
    bins = [
        [float(p[i].mean()), float(y[i].mean())]
        for i in np.array_split(np.argsort(p), 10)
    ]
    return dict(
        brier=float(np.mean((p - y) ** 2)),
        ece=float(np.abs(np.diff(bins, axis=1)).mean()),
        bins=bins,
    )


def matched_false_rate(marg, labels, level=0.1):
    score = marg[:, :, 1:].max(2).ravel()
    truth = labels.ravel()
    correct = (1 + marg[:, :, 1:].argmax(2)).ravel() == truth
    ix = np.argsort(-score)
    last = np.flatnonzero(np.r_[np.diff(score[ix]) != 0, True])
    x = np.r_[0, np.cumsum(truth[ix] == 0)[last] / (truth == 0).sum()]
    y = np.r_[0, np.cumsum(correct[ix])[last] / (truth > 0).sum()]
    return float(np.interp(level, x, y))


def quantify(post, idx, paths, actual):
    b = len(idx)
    q = post.sum(-1)
    prob = q @ ACTIVE.astype(float)
    connected = q @ (STATES >= 2).astype(float)
    both = np.flatnonzero((STATES >= 2).all(1))
    rows = np.isin(idx, both)
    # Destination accuracy also counts a wrongly predicted no-link as an error.
    marg = np.einsum("bz,zsc->bsc", q, np.eye(3)[TARGET])
    labels = TARGET[idx]
    linked = labels > 0
    choice = marg.argmax(2)
    confidence = marg.max(2)
    hits = choice == labels
    # Conditional on presence, score central location under the joint bank.
    sq = []
    cov = []
    for a in range(2):
        ok = ACTIVE[idx, a]
        wc = np.stack([post[:, STATES[:, a] == u].sum(1) for u in (1, 2, 3)], -1)[
            ok
        ].reshape(ok.sum(), -1)
        wc /= wc.sum(1, keepdims=True)
        pos = paths[ok, :, a, :, 1, :].reshape(len(wc), -1, 2)
        mean = (wc[:, :, None] * pos).sum(1)
        dist = ((pos - mean[:, None]) ** 2).sum(2)
        ix = dist.argsort(1)
        rank = (np.take_along_axis(wc, ix, 1).cumsum(1) < 0.9).sum(1)
        limit = dist[np.arange(len(ix)), ix[np.arange(len(ix)), rank]]
        ref = actual[np.arange(b), a, ACTIONS[idx, a], 1][ok]
        d2 = ((ref - mean) ** 2).sum(1)
        sq.extend(d2)
        cov.extend(d2 <= limit)
    nll = -np.log(q[np.arange(b), idx].clip(1e-30))
    return dict(
        n=b,
        matched10=matched_false_rate(marg, labels),
        double=int(rows.sum()),
        nll=float(nll.mean()),
        joint_top1=float(np.mean(q.argmax(1) == idx)),
        presence=calibration(prob, ACTIVE[idx]),
        return_event=calibration(connected, linked),
        choice=calibration(confidence, hits),
        correct_destination=float(hits[linked].mean()),
        false_link=float((choice[~linked] > 0).mean()),
        double_identity=float(
            np.mean(both[np.argmax(q[rows][:, both], axis=1)] == idx[rows])
        ),
        spatial_rmse_px=float(np.sqrt(np.mean(sq))),
        coverage90=float(np.mean(cov)),
        per_block_nll=np.array([x.mean() for x in np.array_split(nll, 16)]).tolist(),
    )


@torch.no_grad()
def evaluate(m, nets, temp, seed, scenario="standard", n=2048, k=32):
    rng = np.random.default_rng(seed)
    ctrl = np.random.default_rng(seed + 777)
    if scenario == "patches":
        m = dict(m, patches=True)
    records = {
        name: [] for name in ("Position", "Envelope", "IQ", "Rotated", "Augmented")
    }
    labels = []
    paths = []
    actual = []
    for _ in range(n // 64):
        lp, x, y, bank_xy, truth = batch(
            m,
            64,
            k,
            rng,
            snr=0.5 if scenario == "weak" else 1.0,
            decohere=scenario == "incoherent",
        )
        labels.append(y.numpy())
        paths.append(bank_xy.numpy())
        actual.append(truth.numpy())
        # Preserve envelope and all spatial structure. Break only phase referencing.
        phase = ctrl.uniform(-np.pi, np.pi, (len(x), 1, 1, 1, 3))
        v = x.numpy()
        c = (np.sinh(v[..., 3:6]) + 1j * np.sinh(v[..., 6:])) * np.exp(1j * phase)
        rotated = torch.Tensor(
            np.concatenate([v[..., :3], np.arcsinh(c.real), np.arcsinh(c.imag)], -1)
        )
        for name in records:
            key = "IQ" if name == "Rotated" else name
            score = (
                torch.zeros((*lp.shape, k))
                if key == "Position"
                else nets[key](rotated if name == "Rotated" else x)
            )
            records[name].append(
                posterior(lp, score, temp.get(key, 1.0)).double().numpy()
            )
    labels = np.concatenate(labels)
    paths = np.concatenate(paths)
    actual = np.concatenate(actual)
    result = {
        name: quantify(np.concatenate(rows), labels, paths, actual)
        for name, rows in records.items()
    }
    for name, rows in records.items():
        pp = np.concatenate(rows)
        half = pp[:, :, : k // 2].sum(2)
        half /= half.sum(1, keepdims=True)
        result[name]["tv_half_bank"] = float(
            0.5 * np.abs(half - pp.sum(2)).sum(1).mean()
        )
    # Matched changes conditional on these snippets, not population CIs.
    both = np.flatnonzero((STATES >= 2).all(1))
    sel = np.isin(labels, both)

    def identified(name):
        q = np.concatenate(records[name]).sum(2)
        return (both[q[sel][:, both].argmax(1)] == labels[sel]).astype(float)

    delta = identified("IQ") - identified("Envelope")
    boot = np.random.default_rng(seed + 345).choice(delta, (2000, len(delta))).mean(1)
    result["IQ"]["paired_delta"] = dict(
        mean=delta.mean(), conditional95=np.quantile(boot, [0.025, 0.975]).tolist()
    )
    return result


@torch.no_grad()
def native(m, nets, temp, seed):
    """Masked measured windows. The envelope-derived pairing is only a proxy."""
    rng = np.random.default_rng(seed)
    q = m["iq"]
    p = m["snippets"]
    i, j = np.where(np.triu(p[:, 0, 0, None] == p[:, 0, 0], 1))
    w = np.stack([p[i], p[j]], 1)
    center = np.rint(w[:, :, [0, 4], 1:].mean((1, 2))).astype(int)
    # Select pairs on endpoints alone after track construction.
    keep = np.max(abs(w[:, :, [0, 4], 1:] - center[:, None, None]), axis=(1, 2, 3)) <= 7
    w, center = w[keep], center[keep]
    t = w[:, 0, 0, 0]
    dz, dx = np.mgrid[-8:9, -8:9]
    y = q[
        t[:, None, None, None] + np.arange(1, 4)[None, :, None, None],
        center[:, 0, None, None, None] + dz,
        center[:, 1, None, None, None] + dx,
    ]
    a = w[:, :, 0, 1:] - center[:, None]
    b = w[:, :, 4, 1:] - center[:, None]
    phase = np.angle(q[tuple(w[:, :, 0].transpose(2, 0, 1))])
    paths = bank((a, a, b), 64, rng)
    x = torch.from_numpy(probes(y, phase, paths))
    # Both return. Fix one of the two orderings as the proxy truth.
    both = np.flatnonzero((STATES >= 2).all(1))
    assert np.array_equal(STATES[both[0]], [2, 3])
    pos = np.column_stack(
        [-np.sum((a - v) ** 2, axis=(1, 2)) / (2 * 2.7**2) for v in (b, b[:, ::-1])]
    )
    stats = {}
    for name in ("Position", *nets):
        s = (
            np.zeros_like(pos)
            if name == "Position"
            else logsumexp(nets[name](x).numpy()[:, both] / temp[name], axis=2)
        )
        stats[name] = dict(
            with_positions=float(np.mean((pos + s).argmax(1) == 0)),
            uniform_prior=float(
                np.mean(s[:, 0] > s[:, 1]) + 0.5 * np.mean(s[:, 0] == s[:, 1])
            ),
            mean_proxy_probability=float(softmax(pos + s, axis=1)[:, 0].mean()),
        )
    return dict(pairs=len(w), unique_starts=len(np.unique(t)), stats=stats)


def run(root):
    torch.set_num_threads(1)
    m = measured(root, 10)
    nets, logs, temp = train_and_scale(m)
    f = histograms(anchors(m, 40000, np.random.default_rng(8310)))
    result = dict(
        temperatures=temp,
        losses=logs,
        anchors=f.tolist(),
        bins=BINS.tolist(),
        train_traces=len(m["chains"]),
        train_snippets=len(m["snippets"]),
        weights={
            n: {k: a.tolist() for k, a in net.state_dict().items()}
            for n, net in nets.items()
        },
    )
    for mouse in (11, 12):
        m = measured(root, mouse)
        mixture = mixture_test(m, f, mouse)
        test = {
            scenario: evaluate(m, nets, temp, 8300 + mouse, scenario)
            for scenario in ("standard", "weak", "incoherent", "patches")
        }
        result[str(mouse)] = dict(
            traces=len(m["chains"]),
            snippets=len(m["snippets"]),
            mixture=mixture,
            evaluation=test,
            native=native(m, nets, temp, 8370 + mouse),
        )
        print(mouse, test["standard"]["IQ"]["paired_delta"], flush=True)
    return result


def train_and_scale(m):
    nets, logs = train(m)
    return nets, logs, calibrate(m, nets)


def load_models(result):
    models = {}
    for name, w in result["weights"].items():
        model = Ratio(3 if name == "Envelope" else 9)
        model.load_state_dict({k: torch.tensor(x) for k, x in w.items()})
        models[name] = model.eval()
    return models


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(
        2, 3, figsize=(11.8, 5.9), gridspec_kw={"width_ratios": [1, 1.22, 1]}
    )
    names = ["Position", "Envelope", "IQ", "Rotated", "Augmented"]
    colors = ["#49576C", "#AA5314", "#007768", "#BC526C", "#5462AF"]
    for k, row in enumerate(ax):
        a = data[str(k + 11)]
        test = a["evaluation"]
        for j, key in enumerate(names):
            x = [
                test[tag][key]["double_identity"]
                for tag in ("standard", "patches", "weak", "incoherent")
            ]
            row[1].plot(
                np.arange(4) + 0.065 * (j - 2),
                x,
                marker="o",
                ms=5.5,
                color=colors[j],
                ls="",
                label=key,
            )
            pred, rate = np.array(test["standard"][key]["presence"]["bins"]).T
            if key in ["IQ", "Rotated", "Envelope", "Augmented"]:
                row[2].plot(pred, rate, "o-", color=colors[j], ms=3, lw=1.5)
        row[1].set(
            xticks=range(4),
            xticklabels=["Nominal", "Crops", "Half amp.", "Random\nphase"],
            ylim=(0.56, 0.86),
            xlim=(-0.5, 3.5),
        )
        row[1].yaxis.set_major_formatter(PercentFormatter(1, 0))
        row[2].plot([0, 1], [0, 1], ls="--", color="#435066", lw=1, zorder=0)
        row[2].set(
            xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[0, 0.5, 1]
        )
        bins = np.array(a["mixture"]["emissions"])
        for cls, tag, col in [(0, "Absent", "#545F70"), (1, "Weak", "#007768")]:
            row[0].plot(np.arange(10), bins[0, cls], "-o", color=col, label=tag, ms=3.5)
        row[0].set(
            xticks=[1, 4, 7], xticklabels=["−1.5", "0.25", "1.75"], ylim=(0, 0.31)
        )
        row[0].set_ylabel("Mouse " + str(k + 11), fontweight="bold", labelpad=9)
        for panel in row:
            panel.spines[["left", "top", "right"]].set_visible(False)
            panel.spines["bottom"].set_color("#A9B6BE")
            panel.tick_params(length=0, pad=4, labelsize=9)
            panel.set_axisbelow(True)
            panel.grid(axis="y", color="#DFE5E8")
    for p, label in zip(
        ax[0], ["IQ bin probability", "Both identities correct", "Observed presence"]
    ):
        p.set_title(label, loc="left", size=12, weight="bold", pad=10)
    ax[0, 0].legend(frameon=False, loc="upper right", fontsize=8, ncol=2)
    ax[1, 0].set_xlabel("Aligned real IQ, first miss", labelpad=7)
    ax[1, 2].set_xlabel("Predicted probability, nominal", labelpad=7)
    fig.legend(
        *ax[0, 1].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False
    )
    fig.subplots_adjust(
        left=0.085, right=0.98, bottom=0.115, top=0.825, wspace=0.31, hspace=0.42
    )
    fig.savefig(OUT / "acoustic_bridge.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(data):
    (OUT / "acoustic_bridge.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    plot(data)


if __name__ == "__main__":
    save(run(Path(sys.argv[1])))
