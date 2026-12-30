"""Joint conditional bridge for first return, exit, motion and IQ coherence."""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize_scalar
from scipy.special import ndtri
from scipy.stats import qmc
import torch
from torch import nn
from . import adaptive_phase as ap
from .adaptive_phase import H, S, OUT, measured, phase_pool


def simulate(m, pool, b, n, mode, rng, frames=(0, 96)):
    # Reuse the spatial prior and observation geometry of adaptive_phase.
    phi = rng.uniform(-np.pi, np.pi, (b, n))
    x = 4 * np.stack([np.cos(phi), np.sin(phi)], -1)
    v = -0.24 * x + rng.normal(0, 0.27, x.shape)
    t = rng.integers(2, H + 1, (b, n))
    r = rng.uniform(-4, 4, x.shape)
    y = ap.sample(ap.geometry(x, v, t, r), rng)
    # D is the number of frames in which this source contributes to the clip.
    # An unlinked source may exit immediately, exit later, or stay to frame 6.
    o = np.arange(b)[:, None]
    j = y.clip(max=n - 1)
    duration = np.where(
        y < n, t[o, j], np.where(y == n, rng.geometric(0.2, (b, n)).clip(max=H), 0)
    )
    pref = rng.random((b, n)) < 0.5
    u = rng.random((b, n, H))
    state = pref
    chain = []
    for h in range(H):
        state = state ^ (u[..., h] < (0.10 if h == 0 else 0.18))
        chain.append(state)
    c = np.stack(chain, -1)
    if mode == "break":
        pref[:] = True
        c[:] = S <= 2
    elif mode == "recover":
        pref[:] = False
        c[:] = S > 2
    elif mode == "static":
        c[:] = pref[..., None]
    elif mode != "switch":
        raise ValueError(mode)
    phase = pool[rng.integers(len(pool), size=(b, n))]
    rand = rng.uniform(-np.pi, np.pi, phase.shape)
    # Coherence is defined relative to the frame-zero phase, including after recovery.
    use = np.concatenate([np.repeat(pref[..., None], 4, axis=-1), c], -1)
    phase = np.where(use, phase - phase[..., 3:4], rand - rand[..., 3:4]) + rng.uniform(
        -np.pi, np.pi, (b, n, 1)
    )
    prefix = np.exp(1j * phase[..., :4])
    pos = ap.paths(x, v, t, r, y, rng)
    pos[S > duration[..., None]] = np.nan
    start = rng.integers(frames[0], frames[1] - H + 1, b)
    z, x0 = rng.integers(14, 186, (2, b, 1, 1, 1))
    field = m["iq"][
        start[:, None, None, None] + S[:, None, None] - 1,
        z + np.arange(-12, 13)[:, None],
        x0 + np.arange(-12, 13),
    ].copy()
    bright = rng.uniform(4, 6, (b, n))
    end = (y < n)[..., None] & (S == duration[..., None])
    a = np.where(end, bright[o, j, None], rng.uniform(0.6, 2.0, (b, n, 1)))
    ap.stamp(field, m["psf"], pos, a * np.exp(1j * phase[..., 4:]))
    births = (~(y[:, :, None] == np.arange(n)).any(1))[..., None] & (S == t[..., None])
    ap.stamp(
        field,
        m["psf"],
        np.broadcast_to(r[:, :, None], pos.shape),
        births * bright[..., None] * np.exp(1j * rand[..., :H]),
    )
    return (x, v, t, r, prefix, field), (y, duration, c, pos)


def probes(obs, k=8):
    """Fixed antithetic Gaussian path quadrature, shared across all edges.
    The returned array includes the line at index 0 and k stochastic nodes.
    """
    x, v, t, r, prefix, field = obs
    b, n = t.shape
    lag = np.column_stack([t, np.full(b, H + 1)])
    if k < 2 or k & (k - 1):
        raise ValueError("k must be a power of two >= 2")
    u = ndtri(qmc.Sobol(H * 2, seed=851).random_base2(int(np.log2(k // 2))))
    walk = 0.48 * np.vstack([np.zeros((1, H * 2)), u, -u]).reshape(-1, H, 2).cumsum(1)
    slope = np.concatenate(
        [(r[:, None] - x[:, :, None]) / t[:, None, :, None], v[:, :, None]], axis=2
    )
    linear = x[:, :, None, None] + slope[..., None, :] * S[:, None]
    delta = np.concatenate([walk, np.zeros((len(walk), 1, 2))], 1)[
        :, lag - 1
    ].transpose(1, 2, 0, 3)
    residual = walk - delta[..., None, :] * S[:, None] / lag[..., None, None, None]
    loc = linear[:, :, :, None] + residual[:, None]
    ix = np.arange(b)[:, None, None, None, None] * H + S - 1
    iq = map_coordinates(
        field.reshape(-1, *field.shape[-2:]),
        [
            np.broadcast_to(ix, loc.shape[:-1]),
            field.shape[-1] // 2 + loc[..., 0],
            field.shape[-1] // 2 + loc[..., 1],
        ],
        order=1,
    )
    z = iq * prefix[:, :, None, None, 3:4].conj()
    q = z / (1 + abs(z))
    end = np.broadcast_to(S == lag[:, None, :, None, None], q.shape)
    a = np.stack([np.log1p(abs(z)), q.real, abs(q.imag), end], -1)
    a = np.where((S <= lag[:, None, :, None, None])[..., None], a, 0.0)
    return torch.tensor(a, dtype=torch.float32), loc


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def inputs(obs, k=8):
    base, e, q, h = ap.observe(*obs)
    z, loc = probes(obs, k)
    b, n = obs[2].shape
    lag = torch.tensor(np.column_stack([obs[2], np.full(b, H + 1)]))
    direct = torch.cat([e, q, h[:, :, None].expand(*e.shape[:-1], 5)], -1)
    return (base, direct, h, z, lag), loc


def duration_law(lag, hazard):
    # Return edges have a point mass. Last edge integrates all delayed exits.
    d = torch.arange(1, H + 1)
    survivor = (1 - hazard) ** (d - 1)
    return torch.where(
        lag[..., None] > H,
        survivor * torch.where(d < H, hazard, 1.0),
        (lag[..., None] == d).float(),
    )


def forward_chain(pot, init, trans):
    """Unnormalized forward messages for every possible last active time."""
    a = init
    messages = []
    obs = pot.exp()
    for h in range(H):
        if h:
            a = a @ trans
        a = a * obs[..., h, :]
        messages.append(a)
    return torch.stack(messages, -2)


def integrate(pot, init, trans, stop):
    msg = forward_chain(pot, init, trans)
    terms = msg.sum(-1) * stop
    edge = terms.sum(-1).mean(-1).log()
    return edge, msg


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial = ap.net(5)
        self.emission = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 2))
        self.trans = nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        self.exit = nn.Parameter(torch.tensor(-1.0))
        self.direct = ap.net(25)
        self.wide = ap.net(25 + H * 6)

    def law(self, h, z, lag, variant="joint"):
        p = self.initial(h).sigmoid()
        init = torch.cat([1 - p, p], -1)[:, :, None, None, :]
        trans = self.trans.softmax(-1)
        if variant == "static":
            trans = torch.eye(2)
        if variant == "independent":
            trans = torch.full((2, 2), 0.5)
        stop = duration_law(lag, self.exit.sigmoid())[:, None, :, None, :]
        if variant == "line":
            z = z[:, :, :, :1]
        pot = 6 * torch.tanh(self.emission(z) / 6)
        return pot, init, trans, stop

    def scores(self, batch):
        base, direct, h, z, lag = batch
        pooled = torch.cat([z[..., :3].mean(3), z[..., :3].std(3)], -1).flatten(-2)
        wide = torch.cat([direct, pooled], -1)

        def add(f):
            return base + torch.cat([f, torch.zeros_like(f[..., :1])], -1)

        law = self.law(h, z, lag)
        e, msg = integrate(*law)
        return (
            dict(
                joint=add(e),
                direct=add(self.direct(direct).squeeze(-1)),
                pooled=add(self.wide(wide).squeeze(-1)),
            ),
            law,
            e,
        )


def latent_loss(law, e, y, d, c):
    """Conditional log loss of the labelled duration and full phase chain,
    integrating over paths. No coherence label is used after exit or return.
    """
    pot, init, T, stop = law
    b, n = y.shape
    o = torch.arange(b)[:, None]
    i = torch.arange(n)[None, :]
    j = y.clip(max=n)
    s = (d - 1).clip(min=0)
    active = torch.arange(H) < d[..., None]
    f = (
        pot[o, i, j]
        .gather(-1, c[:, :, None, :, None].expand(-1, -1, pot.shape[3], -1, 1))
        .squeeze(-1)
    )
    ll = (f * active[:, :, None]).sum(-1).logsumexp(-1) - np.log(pot.shape[3])
    ll = ll + init[o, i, 0, 0, c[:, :, 0]].clamp_min(1e-10).log()
    ll = ll + (T[c[:, :, :-1], c[:, :, 1:]].log() * active[:, :, 1:]).sum(-1)
    ll = ll + stop[o, 0, j, 0, s].log()
    return (e[o, i, j] - ll)[d > 0].sum() / active.sum().clamp(min=1)


def train(m, pool, steps=800):
    rng = np.random.default_rng(85401)
    model = Joint()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for k in range(steps):
        n = 3 + k % 3
        obs, (y, d, c, _) = simulate(m, pool, 24, n, "switch", rng, (0, 64))
        batch, _ = inputs(obs)
        scores, law, e = model.scores(batch)
        y = torch.tensor(y)
        aux = latent_loss(law, e, y, torch.tensor(d), torch.tensor(c).long())
        losses = [ap.nll(f, y).mean() / n for f in scores.values()]
        loss = sum(losses) + 1.25 * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        if k % 100 == 0:
            print(k, [round(a.item(), 4) for a in losses + [aux]], flush=True)
    return model.eval()


def smooth(law):
    """Conditional occupancy by edge, path, frame and phase, including endpoint.
    Derivatives of log evidence equal posterior state probabilities.
    """
    pot, init, T, stop = (x.detach().double() for x in law)
    with torch.enable_grad():
        pot = pot.requires_grad_()
        e, _ = integrate(pot, init, T, stop)
        return torch.autograd.grad(e.sum(), pot)[0].numpy()


def categorical(p, rng):
    c = np.cumsum(p, axis=-1)
    return (c <= rng.random(c.shape[:-1] + (1,)) * c[..., -1:]).sum(-1)


def draw(scores, law, loc, rng):
    """Generate an exclusive cover, active lengths, paths and coherence states."""
    y = ap.sample(scores.detach(), rng)
    b, n = y.shape
    o = np.arange(b)[:, None]
    i = np.arange(n)[None, :]
    j = y.clip(max=n)
    pot, init, T, stop = (x.detach().double() for x in law)
    f = forward_chain(pot, init, T).numpy()[o, i, j]
    mass = f.sum(-1) * stop.expand(-1, n, -1, -1, -1).numpy()[o, i, j]
    a = categorical(mass.reshape(b, n, -1), rng)
    path = a // H
    d = np.where(y == n + 1, 0, a % H + 1)
    f = f[o, i, path]
    c = np.full((b, n, H), -1)
    for h in reversed(range(H)):
        prob = f[:, :, h]
        if h < H - 1:
            prob = prob * np.where(
                (d > h + 1)[..., None], T.numpy().T[c[:, :, h + 1]], 1.0
            )
        c[:, :, h] = np.where(d > h, categorical(prob, rng), -1)
    x = loc[o, i, j, path].copy()
    x[S > d[..., None]] = np.nan
    return y, d, c, x


def diagnostics(p, law, loc, truth):
    y, d, c, pos = truth
    b, n = y.shape
    o = np.arange(b)[:, None]
    i = np.arange(n)[None, :]
    occ = smooth(law)
    # Activity ends at exit OR after the first return. Coherence is defined
    # only while active. Aggregate without access to the true link.
    state = (p[:, :, :-1, None, None] * occ.sum(3)).sum(2)
    alive = state.sum(-1)
    ph = state[..., 1] / np.maximum(alive, 1e-14)
    conditional = (
        occ[:, :, n].sum((2, 4)) * p[:, :, n, None] / p[:, :, n:].sum(2, keepdims=True)
    )
    # Posterior spatial mean conditional on endpoint, and the full mean
    # conditional only on activity in the current frame.
    w = occ.sum(-1)
    part = (w[..., None] * loc).sum(3)
    mean = (part * p[:, :, :-1, None, None]).sum(2) / np.maximum(
        alive[..., None], 1e-12
    )
    link = y < n
    use = (S < d[..., None]) & link[..., None]
    good = y.clip(max=n)
    pred = part[o, i, good]
    line = loc[o, i, good, 0]
    active = S <= d[..., None]

    def err(z, keep):
        return ((z[keep] - pos[keep]) ** 2).sum(-1)

    return dict(
        conditional=conditional[~link],
        abs_truth=active[~link],
        alive=alive,
        ph=ph,
        active=active,
        c=c,
        err=err(pred, use),
        old=err(line, use),
        full=err(mean, active),
    )


def combine(parts):
    a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    active = a["active"]
    c = a["c"]
    ph = a["ph"]
    switch = (c[..., 1:] != c[..., :-1]) & active[..., 1:]
    return dict(
        active=ap.reliability(a["alive"], active),
        presence_given_no_return=ap.reliability(a["conditional"], a["abs_truth"]),
        prior_presence_brier=float(
            ((0.35 * 0.8 ** (S - 1) - a["abs_truth"]) ** 2).mean()
        ),
        phase=ap.gate_metrics(ph[active], c[active]),
        phase_at_t=[
            ap.reliability(ph[..., h][active[..., h]], c[..., h][active[..., h]])[
                "brier"
            ]
            for h in range(H)
        ],
        phase_after_switch=(
            float(((ph[..., 1:][switch] - c[..., 1:][switch]) ** 2).mean())
            if switch.any()
            else None
        ),
        mean_coherence=[float(ph[..., h][active[..., h]].mean()) for h in range(H)],
        truth_coherence=[float(c[..., h][active[..., h]].mean()) for h in range(H)],
        conditional_rmse=float(np.sqrt(a["err"].mean())),
        line_rmse=float(np.sqrt(a["old"].mean())),
        active_rmse=float(np.sqrt(a["full"].mean())),
        interior=len(a["old"]),
    )


def previous():
    data = json.loads((OUT / "adaptive_phase.json").read_text())
    model = ap.models()
    model.load_state_dict({k: tensor(v) for k, v in data["weights"].items()})
    return model.eval(), data["inverse_temperatures"]


@torch.no_grad()
def predict(model, obs, old, k=8):
    batch, loc = inputs(obs, k)
    base, _, h, z, lag = batch
    scores, law, _ = model.scores(batch)
    laws = dict(joint=law)
    for name in ["static", "independent", "line"]:
        alt = model.law(h, z, lag, name)
        e, _ = integrate(*alt)
        scores[name] = base + torch.cat([e, torch.zeros_like(e[..., :1])], -1)
        if name == "independent":
            laws[name] = alt
    if old:
        prev, sc = old
        frozen, _ = ap.heads(prev, ap.observe(*obs))
        for name in ["matched", "revised", "envelope"]:
            scores[name] = frozen[name].double() * sc[name]
    return scores, laws, loc


def calibrate(model, m, pool):
    obs, (y, *_) = simulate(
        m, pool, 512, 5, "switch", np.random.default_rng(8555), (64, 96)
    )
    y = torch.tensor(y)
    scores, _, _ = predict(model, obs, None)
    # This scales log edge evidence only. Within-edge latent laws are unchanged.
    return {
        k: float(
            minimize_scalar(
                lambda scale: ap.nll(a.double() * scale, y).mean().item(),
                bounds=(0.2, 2),
                method="bounded",
            ).x
        )
        for k, a in scores.items()
    }


def compare(pred, y, t, seed):
    results = {}
    raw = {}
    for name, s in pred.items():
        results[name], raw[name] = ap.evaluate(s, y, t)
    boot = np.random.default_rng(seed + 81).integers(len(t), size=(2000, len(t)))
    for name, a in raw.items():
        if name == "joint":
            continue
        d = raw["joint"] - a
        for tag, num, den in [
            ("identity", d[:, 0], a[:, 1]),
            ("nll", d[:, 2], np.ones(len(t))),
        ]:
            results[name]["joint_minus_this_" + tag] = [
                num.sum() / den.sum(),
                *np.quantile(num[boot].sum(1) / den[boot].sum(1), [0.025, 0.975]),
            ]
    return results


def experiment(model, old, scale, m, pool, mode, seed, n=8, b=512, k=8):
    rng = np.random.default_rng(seed)
    if mode in ("legacy", "abrupt"):
        obs, y, _ = ap.scenes(
            m, pool, b, n, "mixed" if mode == "legacy" else "break", rng
        )
    else:
        obs, (y, d, c, pos) = simulate(m, pool, b, n, mode, rng)
    predictions = []
    diagnostic = {"joint": [], "independent": []}
    for lo in range(0, b, 64):
        sl = slice(lo, lo + 64)
        scores, laws, loc = predict(model, tuple(a[sl] for a in obs), old, k)
        s = {name: a.double() * scale.get(name, 1.0) for name, a in scores.items()}
        predictions.append(s)
        if mode not in ("legacy", "abrupt"):
            for key, law in laws.items():
                p = ap.marginal(s[key])
                diagnostic[key].append(
                    diagnostics(p, law, loc, (y[sl], d[sl], c[sl], pos[sl]))
                )
    results = compare(
        {key: torch.cat([a[key] for a in predictions]) for key in s}, y, obs[2], seed
    )
    if mode not in ("legacy", "abrupt"):
        for name, stats in diagnostic.items():
            results[name]["latent"] = combine(stats)
    results["returns"] = int((y < n).sum())
    print(
        seed,
        mode,
        [
            (
                name,
                round(float(z["identity"]) * 100, 1),
                round(float(z["joint_nll_per_source"]), 3),
            )
            for name, z in results.items()
            if isinstance(z, dict)
        ],
        flush=True,
    )
    return results


def native(model, m, scale):
    """Same overlapping windows as adaptive_phase. No synthetic IQ or new labels.
    Use the envelope link only for the endpoint-conditional localization audit.
    """
    iq = m["iq"]
    rng = np.random.default_rng(9987)
    line = []
    errors = {9: [], 65: []}
    out = dict(sources=0, windows=0, linked=0)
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
        y = np.argsort(j)
        out["windows"] += 1
        out["sources"] += n
        for k in [8, 64]:
            scores, laws, loc = predict(model, tuple(a[None] for a in obs), None, k)
            if k == 8:
                p = ap.marginal(scores["joint"].double() * scale["joint"])
                out["linked"] += int((ap.decide(p)[0] == y).sum())
            w = smooth(laws["joint"]).sum(-1)
            mean = (w[..., None] * loc).sum(3)
            for i, a in enumerate(tracks):
                end = t[i] - 1
                gt = a[4 : 4 + end, 1:] - 100
                if k == 8:
                    line.extend(((loc[0, i, y[i], 0, :end] - gt) ** 2).sum(1))
                errors[k + 1].extend(((mean[0, i, y[i], :end] - gt) ** 2).sum(1))
    out["interior"] = len(line)
    out["rmse"] = {
        str(key): np.sqrt(np.mean(val))
        for key, val in dict(
            line=line, **{str(k): v for k, v in errors.items()}
        ).items()
    }
    return out


def dense(model, scale, m, pool, seed):
    """Sensitivity to quadrature size, holding weights and temperature fixed."""
    obs, truth = simulate(m, pool, 512, 8, "switch", np.random.default_rng(seed))
    y = truth[0]
    scores = []
    stats = []
    for lo in range(0, len(y), 16):
        sl = slice(lo, lo + 16)
        batch, loc = inputs(tuple(a[sl] for a in obs), 64)
        with torch.no_grad():
            pred, law, _ = model.scores(batch)
            a = pred["joint"].double() * scale["joint"]
        scores.append(a)
        stats.append(diagnostics(ap.marginal(a), law, loc, tuple(z[sl] for z in truth)))
    result, _ = ap.evaluate(torch.cat(scores), y, obs[2])
    result["latent"] = combine(stats)
    return result


def duration_probs(score, law):
    """Distribution of D=0,...,6 conditional on no observed return."""
    f = forward_chain(*law[:3])[:, :, -1]
    mass = (f.sum(-1) * law[-1][:, :, -1]).mean(-2)
    u = score[:, :, -2:].softmax(-1)
    return torch.cat([u[..., 1:], u[..., :1] * mass / mass.sum(-1, keepdim=True)], -1)


def correct(score, law, params):
    """Conditional recalibration preserves the total no-return weight.
    The tilt is constant across paths and phase histories at fixed duration.
    """
    prob = duration_probs(score, law).double().clamp_min(1e-14)
    prior, beta = params
    adjusted = (tensor(prior).double().log() * (1 - beta) + beta * prob.log()).softmax(
        -1
    )
    out = score.clone()
    out[:, :, -2:] = (
        score[:, :, -2:].logsumexp(-1, keepdim=True)
        + torch.stack([adjusted[..., 1:].sum(-1), adjusted[..., 0]], -1).log()
    )
    pot, init, T, stop = law
    revised = stop.expand(-1, score.shape[1], -1, -1, -1).double().clone()
    revised[:, :, -1, 0, :] *= adjusted[..., 1:] / prob[..., 1:]
    return out, (pot, init, T, revised)


def fit_duration(model, m, scale):
    rng = np.random.default_rng(8556)
    obs, (y, d, *_) = simulate(m, phase_pool(m), 1024, 5, "switch", rng, (64, 96))
    probs = []
    for lo in range(0, len(y), 64):
        scores, laws, _ = predict(model, tuple(a[lo : lo + 64] for a in obs), None)
        probs.append(
            duration_probs(scores["joint"].double() * scale["joint"], laws["joint"])
        )
    target = torch.tensor(d[y >= 5])
    prior = torch.bincount(target, minlength=H + 1).double() + 0.5
    prior /= prior.sum()
    logp = torch.cat(probs)[y >= 5].clamp_min(1e-14).log()

    def loss(beta):
        return nn.functional.cross_entropy(
            beta * logp + (1 - beta) * prior.log(), target
        ).item()

    beta = minimize_scalar(loss, bounds=(0, 1), method="bounded").x
    return prior.tolist(), float(beta)


def audit_duration(model, scale, m, seed, params):
    obs, truth = simulate(
        m, phase_pool(m), 512, 8, "switch", np.random.default_rng(seed)
    )
    y, d = truth[:2]
    stats = []
    prior = np.array(params[0])[1:][::-1].cumsum()[::-1]
    for lo in range(0, len(y), 64):
        sl = slice(lo, lo + 64)
        scores, laws, loc = predict(model, tuple(a[sl] for a in obs), None)
        score, law = correct(
            scores["joint"].double() * scale["joint"], laws["joint"], params
        )
        stats.append(
            diagnostics(ap.marginal(score), law, loc, tuple(z[sl] for z in truth))
        )
    out = combine(stats)
    out["fitted_prior_brier"] = float(((prior - (S <= d[y >= 8, None])) ** 2).mean())
    return out


def benchmark(model, root):
    m = measured(root, 10)
    scale = calibrate(model, m, phase_pool(m))
    old = previous()
    data = dict(
        inverse_temperatures=scale,
        weights={k: v.tolist() for k, v in model.state_dict().items()},
        transition=model.trans.softmax(-1).tolist(),
        hazard=model.exit.sigmoid().item(),
        test={},
    )
    data["duration_fit"] = fit_duration(model, m, scale)
    for j in [11, 12]:
        m = measured(root, j)
        pool = phase_pool(m)
        group = {}
        for mode in ["switch", "break", "recover", "static", "legacy", "abrupt"]:
            seed = j * 10000 + (87 if mode in ("legacy", "abrupt") else 851)
            group[mode] = experiment(model, old, scale, m, pool, mode, seed)
        group["native"] = native(model, m, scale)
        group["dense"] = dense(model, scale, m, pool, j * 10000 + 851)
        group["duration_audit"] = audit_duration(
            model, scale, m, j * 10000 + 851, data["duration_fit"]
        )
        data["test"][str(j)] = group
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "latent_coherence.json").write_text(json.dumps(data, allow_nan=False))
    return data


def figure(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    groups = list(data["test"].values())
    colors = ["#146f72", "#b64c25", "#506581"]
    a, b, c = axes
    for i, (name, label) in enumerate(
        [("joint", "Joint bridge"), ("pooled", "Direct IQ"), ("static", "Fixed state")]
    ):
        y = [
            np.mean([g[k][name]["identity"] for g in groups])
            for k in ["switch", "break", "recover"]
        ]
        a.bar(np.arange(3) + 0.25 * (i - 1), y, 0.23, label=label, color=colors[i])
    a.set_xticks(range(3), ["Switching", "Loss", "Recovery"])
    a.set_ylim(0, 0.45)
    a.set_ylabel("Correct identity among returns")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    for k, color, label in [
        ("break", colors[1], "Loss"),
        ("recover", colors[0], "Recovery"),
    ]:
        z = [g[k]["joint"]["latent"] for g in groups]
        b.plot(
            S,
            np.mean([u["mean_coherence"] for u in z], 0),
            "-o",
            lw=2,
            color=color,
            label=label,
        )
        b.step(
            S,
            z[0]["truth_coherence"],
            where="mid",
            ls="--",
            lw=1.5,
            color=color,
            alpha=0.72,
        )
    b.set_xticks(S)
    b.set_xlabel("Frame after last detection")
    b.set_ylabel("Mean probability of coherence")
    b.set_ylim(-0.04, 1.04)
    c.plot([0, 0.85], [0, 0.85], ls="--", lw=1, color="#9da7b7")
    for j, g in enumerate(groups):
        for style, label, vals in [
            (":", "Raw", g["switch"]["joint"]["latent"]),
            ("-", "Adjusted", g["duration_audit"]),
        ]:
            x, y = np.array(vals["presence_given_no_return"]["bins"]).T
            c.plot(
                x,
                y,
                ls=style,
                lw=2,
                marker="o" if style == "-" else None,
                ms=3,
                color=colors[j],
                label=f"Mouse {j+11}" if style == "-" else None,
            )
    c.set(
        xlim=(0, 0.85),
        ylim=(0, 0.85),
        xlabel="Predicted presence",
        ylabel="Observed frequency",
    )
    for ax, title in zip(
        axes,
        ["A   Eight sources", "B   Change after frame two", "C   No observed return"],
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
            handlelength=1.5,
            columnspacing=1.1,
        )
    fig.subplots_adjust(left=0.065, bottom=0.29, top=0.88, right=0.99, wspace=0.36)
    fig.savefig(OUT / "latent_coherence.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def posterior(obs, adjusted=False, k=8):
    """Load published weights and return edge marginals and a joint sampler.

    obs = (x, v, t, r, prefix, field) as returned by simulate. Source and
    candidate positions are relative to the center of the square IQ field.
    Pass a NumPy Generator to the sampler to get (y, D, C, X).
    """
    data = json.loads((OUT / "latent_coherence.json").read_text())
    model = Joint()
    model.load_state_dict({key: tensor(a) for key, a in data["weights"].items()})
    pred, laws, loc = predict(model.eval(), obs, None, k)
    a = pred["joint"].double() * data["inverse_temperatures"]["joint"]
    law = laws["joint"]
    if adjusted:
        a, law = correct(a, law, data["duration_fit"])
    return ap.marginal(a), lambda rng: draw(a, law, loc, rng)


def main(root):
    torch.set_num_threads(1)
    torch.manual_seed(850)
    m = measured(root, 10)
    model = train(m, phase_pool(m))
    figure(benchmark(model, root))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
