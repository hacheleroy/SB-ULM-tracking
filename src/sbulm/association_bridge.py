"""Learn a stationary motion prior and sample full associations with two-sided messages."""

from pathlib import Path
import json, sys
import numpy as np
import torch
from .learned_sweep import (
    OUT,
    simulate,
    phases,
    paths,
    correct,
    anchor,
    evaluate,
    interval,
)

NOISE = [0.065, 0.0975, 0.13]


def dynamics(p, reverse=False):
    a, omega, rho = p[:3]
    c, s = np.cos(omega), np.sin(omega)
    if reverse:
        return (
            c,
            -rho * s,
            s,
            rho * c,
            a * (1 - rho * rho) * s * s,
            -a * (1 - rho * rho) * c * s,
            a * (1 - rho * rho) * c * c,
        )
    return c, s, -rho * s, rho * c, 0.0, 0.0, a * (1 - rho * rho)


def align(y, m, h):
    idx = h.argsort(-1)
    return y.gather(-2, idx[..., None].expand_as(y)), m.gather(-1, idx)


def fit(pool, kappa):
    # Marginal likelihood of labeled simulated tracks. The two Cartesian axes
    # are independent replicas of a damped rotation with isotropic stationary law.
    y, m, h = simulate(13518, 96, 40, pool)
    z, ok = align(y, m, h)
    x = z[..., :2].transpose(1, 2).reshape(-1, 40, 2).double()
    mask = ok.transpose(1, 2).reshape(-1, 40).double()
    lag = (torch.arange(40)[:, None] - torch.arange(40)).abs()
    t = torch.tensor([-0.8, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([t], line_search_fn="strong_wolfe", max_iter=25)

    def params():
        return t[0].exp(), t[1].exp(), t[2].sigmoid()

    def obj():
        opt.zero_grad()
        a, o, r = params()
        c, s = o.cos(), o.sin()
        f = torch.stack([c, s, -r * s, r * c]).reshape(2, 2)
        u = t.new_tensor([1.0, 0.0])
        seq = []
        for _ in range(40):
            seq.append(a * u[0])
            u = f @ u
        K = torch.stack(seq)[lag] * mask[:, :, None] * mask[
            :, None, :
        ] + torch.diag_embed(1 - mask + mask * NOISE[0] ** 2)
        L = torch.linalg.cholesky(K)
        loss = (
            L.diagonal(dim1=-1, dim2=-2).log().sum() * 2
            + 0.5 * torch.linalg.solve_triangular(L, x, upper=False).square().sum()
        ) / len(x)
        loss.backward()
        return loss

    opt.step(obj)
    return [float(z.detach()) for z in params()] + [float(kappa)]


def initial(y, a):
    x = torch.zeros_like(y[..., :2])
    z = x[..., 0]
    return x, x, z + a, z, z + a, z, z


def predict(st, d):
    x, v, p, b, q, ang, age = st
    c, s, r, t, u, h, k = d
    return (
        c * x + s * v,
        r * x + t * v,
        c * c * p + 2 * c * s * b + s * s * q + u,
        c * r * p + (c * t + s * r) * b + s * t * q + h,
        r * r * p + 2 * r * t * b + t * t * q + k,
        ang,
        age + 1,
    )


def observe(st, y, ok, R):
    x, v, p, b, q, ang, age = st
    err = y[..., :2] - x
    S = p + R
    ll = -ok.double() * (S.log() + 0.5 * err.square().sum(-1) / S)
    f = ok * p / S
    g = ok * b / S
    return (
        x + f[..., None] * err,
        v + g[..., None] * err,
        (1 - f) * p,
        b * (1 - f),
        q - b * g,
        torch.where(ok, y[..., 2], ang),
        torch.where(ok, 0.0, age),
    ), ll


def information(st):
    x, v, p, b, q, ang, age = st
    det = p * q - b * b
    u, w, k = q / det, -b / det, p / det
    return (
        u,
        w,
        k,
        u[..., None] * x + w[..., None] * v,
        w[..., None] * x + k[..., None] * v,
        ang,
        age,
    )


def joins(left, right, params, terminal=False):
    # Overlap integral of predicted prefix and filtered suffix divided by the
    # stationary prior. Constants per row or column cancel for every permutation.
    a, _, _, kappa = params
    u, b, q, x, v, t, i = [h.unsqueeze(2) for h in information(left)]
    r, c, f, y, w, l, j = [h.unsqueeze(1) for h in information(right)]
    A, B, C = u + r - 1 / a, b + c, q + f - 1 / a
    det = A * C - B.square()
    h, k = x + y, v + w
    logp = (
        0.5
        * (C * h.square().sum(-1) - 2 * B * (h * k).sum(-1) + A * k.square().sum(-1))
        / det
        - det.log()
    )
    concentration = kappa / (i + j)
    logp += concentration * ((t - l).cos() - 1) - torch.special.i0e(concentration).log()
    # Visibility at the last frame is forced. The reverse transition differs
    # by separable terms, immaterial to a permutation of the continuing tracks.
    if not terminal:
        prob = torch.where(i == 1, 0.92, 0.45).double()
        logp += torch.where(j == 0, prob, 1 - prob).log()
    return logp


def proposal(logp, current):
    m = logp.gather(1, current[:, :, None].expand_as(logp))
    i, j = torch.triu_indices(m.shape[1], m.shape[1], 1)
    gain = m[:, i, j] + m[:, j, i] - m[:, i, i] - m[:, j, j]
    rates = gain.sigmoid()
    return rates, 1 + rates.sum(1)


def transition(logp, current, rng):
    # Barker rates satisfy g(delta)/g(-delta)=exp(delta). Correct for both
    # local normalizers, leaving the full conditional invariant.
    i, j = torch.triu_indices(current.shape[1], current.shape[1], 1)
    rates, z = proposal(logp, current)
    u = torch.rand(len(z), generator=rng, dtype=z.dtype) * z
    ix = (rates.cumsum(1) < u[:, None]).sum(1)
    a, b = i[ix % len(i)], j[ix % len(i)]
    row = torch.arange(len(z))
    p = current.clone()
    p[row, a], p[row, b] = current[row, b], current[row, a]
    _, zp = proposal(logp, p)
    take = (ix < len(i)) & (torch.rand(len(z), generator=rng, dtype=z.dtype) * zp < z)
    return torch.where(take[:, None], p, current)


def sample_noise(y, m, params, rng):
    R = y.new_tensor(NOISE).square()[None, :, None]
    state = initial(y[0, :, None], params[0])
    d = dynamics(params)
    logp = 0
    for z, o in zip(y, m):
        state, ll = observe(predict(state, d), z[:, None], o[:, None], R)
        logp = logp + ll.sum(-1)
    ix = torch.multinomial(logp.softmax(-1), 1, generator=rng)
    return R.flatten()[ix]


def sweep(obs, vis, hist, params, rng, reverse=False, adaptive=True):
    b, T, k, n = hist.shape
    h = hist.transpose(0, 1).reshape(T, b * k, n)
    y, m = (v.repeat_interleave(k, 0).transpose(0, 1) for v in (obs.double(), vis))
    raw, mask = align(y, m, h)
    R = (
        sample_noise(raw, mask, params, rng)
        if adaptive
        else y.new_full((b * k, 1), NOISE[0] ** 2)
    )
    if reverse:
        raw, mask, h = (v.flip(0) for v in (raw, mask, h))
    f, r = dynamics(params, reverse), dynamics(params, not reverse)
    st = initial(raw[0], params[0])
    right = [None] * T
    for t in range(T - 1, 0, -1):
        st, _ = observe(predict(st, r), raw[t], mask[t], R)
        right[t] = st
    left, _ = observe(initial(raw[0], params[0]), raw[0], mask[0], R)
    current = torch.arange(n).expand(b * k, n)
    seq = [h[0]]
    for t in range(1, T):
        pred = predict(left, f)
        logp = joins(pred, right[t], params, t == (1 if reverse else T - 1))
        current = transition(logp, current, rng)
        seq.append(current.gather(1, h[t]))
        z, ok = align(raw[t], mask[t], current)
        left, _ = observe(pred, z, ok, R)
    out = torch.stack(seq, 1).reshape(b, k, T, n).transpose(1, 2)
    return (anchor(out.flip(1)) if reverse else out), R.sqrt().mean().item()


def run(folder, m):
    pool = lambda j: phases(np.load(folder / f"iq{j}.npy"), 3)
    if m == 10:
        p, info = pool(m)
        params = fit(p, info["kappa"])
        print(params, flush=True)
        (folder / "motion_fit.json").write_text(json.dumps(params))
        return
    params = json.loads((folder / "motion_fit.json").read_text())
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    iq, _ = pool(m)
    result = {}
    for i, sd in enumerate(NOISE):
        obs, vis, ids = simulate(12000 + m * 200 + 128, 32, 128, iq)
        noise = torch.randn(
            obs[..., :2].shape, generator=torch.Generator().manual_seed(882 + m)
        )
        obs[..., :2] += vis[..., None] * noise * np.sqrt(sd**2 - NOISE[0] ** 2)
        h = paths(obs, vis, theta)
        init = correct(obs, vis, h, torch.Tensor([0.5, 0.5, 1.0, 6.66, 0.5]))
        base, control = evaluate(init, vis, ids)
        rows = {"Kalman": base}
        for adaptive in (False, True):
            rng = torch.Generator().manual_seed(910 + m)
            z = init
            for j in range(4 if adaptive else 2):
                z, estimate = sweep(obs, vis, z, params, rng, j % 2 == 1, adaptive)
                if j % 2 == 0:
                    continue
                tag = ("Adaptive" if adaptive else "Fixed") + str((j + 1) // 2)
                stats, x = evaluate(z, vis, ids)
                stats.update(noise=estimate, paired_delta95=interval(x, control))
                rows[tag] = stats
                print(
                    m,
                    sd,
                    tag,
                    base["final_accuracy"],
                    stats["final_accuracy"],
                    stats["final_brier"],
                    estimate,
                    flush=True,
                )
        result[str(sd)] = rows
        (folder / f"bridge{m}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
