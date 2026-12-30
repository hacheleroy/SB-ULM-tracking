"""Space-time IQ covariance and continuous-gain bridges for overlapping bubbles."""

import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .complex_field import L, H, OUT, measured, fit, atom


def split_movie(raw):
    """Fit spatial clutter modes and depth scales using frames 0..47 only."""
    a = raw.reshape(-1, 96)
    u, _, _ = np.linalg.svd(a[:, :48], full_matrices=False)
    u = u[:, :3]
    z = (a - u @ (u.conj().T @ a)).reshape(raw.shape)
    scale = np.median(abs(z[:, :, :48]), axis=(1, 2))
    return np.moveaxis(z / np.maximum(scale[:, None, None], 1e-8), 2, 0)


def tiles(z):
    return z.reshape(-1, 8, L, 8, L).transpose(1, 3, 0, 2, 4).reshape(64, -1, L, L)


def windows(z):
    """Disjoint clips of six frames in each spatial tile."""
    return tiles(z).reshape(64, -1, H, L, L)


def fft(z):
    return np.fft.fft2(z, norm="ortho")


def ifft(z):
    return np.fft.ifft2(z, norm="ortho")


def covariances(train):
    # Stationary in space within 25x25 periodic tiles. Toeplitz in time.
    f = fft(tiles(train))
    power = np.abs(f) ** 2
    lags = np.stack(
        [power.mean(1)]
        + [(f[:, k:] * f[:, :-k].conj()).sum(1) / f.shape[1] for k in range(1, H)],
        -1,
    )

    def toeplitz(a):
        delta = np.subtract.outer(np.arange(H), np.arange(H))
        C = a[..., abs(delta)]
        return np.where(delta >= 0, C, C.conj()) + 0.01 * np.eye(H)

    pooled = lags.mean(0)
    # Shrink tile estimates towards the pooled spectrum on this acquisition.
    local = 0.75 * lags + 0.25 * pooled
    # In a second control, use a common normalized temporal kernel across spatial frequencies.
    temporal = pooled.mean((0, 1))
    separable = pooled[..., :1] * temporal / temporal[0]
    return dict(
        pooled=toeplitz(pooled), local=toeplitz(local), separable=toeplitz(separable)
    )


def condition(C, seen, query):
    """Coefficients and variances of the proper complex conditional law."""
    K = C[..., seen, :][..., :, seen]
    row = C[..., query, :][..., :, seen]
    W = np.linalg.solve(K, row.conj().swapaxes(-2, -1)).conj().swapaxes(-2, -1)
    v = (np.diagonal(C, axis1=-2, axis2=-1)[..., query] - (W * row.conj()).sum(-1)).real
    return W, v


def predict(C, obs, seen, query, drift=False):
    if C.ndim == 4:
        C = C[None]
    W, v = condition(C, seen, query)
    if drift:
        # Universal kriging with an unknown complex level per spatial frequency.
        K = C[..., seen, :][..., :, seen]
        u = np.linalg.inv(K).sum(-2)
        r = u.sum(-1, keepdims=True).real
        bias = 1 - W.sum(-1)
        W = W + bias[..., None] * (u / r)[..., None, :]
        v = v + abs(bias) ** 2 / r
    return ifft(np.einsum("tzxqs,tbszx->tbqzx", W, fft(obs))), v


def score(z, pred):
    err = abs(z - pred) ** 2
    power = abs(z) ** 2
    ratio = err.sum((2, 3, 4)) / np.maximum(power.sum((2, 3, 4)), 1e-12)
    return dict(
        nmse=err.sum() / power.sum(),
        median_clip=np.median(ratio),
        tile_ratio=(err.sum((1, 2, 3, 4)) / power.sum((1, 2, 3, 4))).tolist(),
    )


def prediction_tests(train, test, source):
    out = {}
    target = covariances(train)
    blocks = windows(test)
    for mode, query, seen in [
        ("one", [2], [0, 1, 3, 4, 5]),
        ("two", [2, 3], [0, 1, 4, 5]),
        ("future", [5], [0, 1, 2, 3, 4]),
    ]:
        z = blocks[:, :, query]
        obs = blocks[:, :, seen]
        if mode == "future":
            ref = obs[:, :, -1:]
        else:
            u = np.arange(1, len(query) + 1)[None, None, :, None, None] / (
                1 + len(query)
            )
            ref = (1 - u) * obs[:, :, 1:2] + u * obs[:, :, 2:3]
        d = dict(
            reference=score(z, ref),
            average=score(z, np.broadcast_to(obs.mean(2, keepdims=True), z.shape)),
        )
        for name, cov in dict(
            frozen=source,
            **target,
            level=target["pooled"],
            level_frozen=source,
            level_separable=target["separable"],
        ).items():
            pred, v = predict(cov, obs, seen, query, name.startswith("level"))
            residual = fft(z - pred)
            var = v.transpose(0, 3, 1, 2)[:, None]
            d[name] = score(z, pred)
            d[name]["nll"] = float(
                (np.log(np.pi * var) + abs(residual) ** 2 / var).mean()
            )
            d[name]["coverage90"] = float(
                (abs(residual) ** 2 < -np.log(0.1) * var).mean()
            )
            d[name]["better_tiles"] = int(
                (np.array(d[name]["tile_ratio"]) < d["reference"]["tile_ratio"]).sum()
            )
        out[mode] = d
    return out


def track_pairs(m):
    pair = np.concatenate([np.stack([a[:-1], a[1:]], 1) for a in m["chains"]])
    z = m["iq"][tuple(pair.transpose(2, 0, 1))]
    return pair[:, 1, 1:] - pair[:, 0, 1:], z


def transition(delta, theta):
    # Modulus bounded below one and a displacement-dependent phase drift.
    return expit(theta[0]) * np.exp(
        -theta[1] * (delta**2).sum(-1) + 1j * (theta[2] + delta @ theta[3:])
    )


def fit_amplitude(m):
    delta, z = track_pairs(m)

    def loss(theta):
        rho = transition(delta, theta)
        return np.mean(abs(z[:, 1] - rho * z[:, 0]) ** 2)

    result = {}
    for name in ["constant", "motion"]:
        bounds = [(-5, 7), (0, 2), (-np.pi, np.pi), (-np.pi, np.pi), (-np.pi, np.pi)]
        if name == "constant":
            for j in [1, 3, 4]:
                bounds[j] = (0, 0)
        opt = minimize(loss, [2.0, 0, 0, 0, 0], bounds=bounds, method="L-BFGS-B")
        if not opt.success:
            raise RuntimeError(opt.message)
        result[name] = opt.x
    return result


def track_test(m, fits):
    delta, z = track_pairs(m)
    pred = dict(
        carry=z[:, 0], **{k: transition(delta, p) * z[:, 0] for k, p in fits.items()}
    )
    move = (delta != 0).any(1)
    out = {}
    for name, use in [
        ("all", np.ones(len(z), bool)),
        ("moving", move),
        ("stationary", ~move),
    ]:
        out[name] = dict(
            count=int(use.sum()),
            **{
                k: float(
                    np.sum(abs(p[use] - z[use, 1]) ** 2) / np.sum(abs(z[use, 1]) ** 2)
                )
                for k, p in pred.items()
            },
        )
    return out


def native(root):
    m = measured(root, 10)
    fits = fit_amplitude(m)
    source = covariances(split_movie(np.load(root / "iq10.npy"))[:48])["pooled"]
    out = dict(parameters={k: v.tolist() for k, v in fits.items()}, native={})
    for j in [11, 12]:
        iq = split_movie(np.load(root / f"iq{j}.npy"))
        pred = prediction_tests(iq[:48], iq[48:], source)
        tr = track_test(measured(root, j), fits)
        out["native"][str(j)] = dict(field=pred, tracks=tr)
        print(j, tr, flush=True)
        for k, r in pred.items():
            print(
                k,
                [
                    (name, round(float(z["nmse"]), 4), z.get("better_tiles"))
                    for name, z in r.items()
                ],
                flush=True,
            )
    return out


# Pilot: two tracklets with known survival, unknown interior motion and endpoint order.
def precision(C, mode):
    if mode in ("white", "demeaned"):
        C = C * np.eye(H)
    P = np.linalg.inv(C)
    if mode in ("level", "demeaned"):
        u = P.sum(-1)
        P = P - u[..., None] * u.conj()[..., None, :] / u.sum(-1).real[..., None, None]
    return P


def prepare(data, psf, C, mode):
    """Sufficient statistics for all positions under a fixed space-time covariance."""
    P = precision(C, mode)
    a = np.fft.fft2(psf)
    b = np.einsum("xyij,bjxy->bixy", P, np.fft.fft2(data), optimize=True)
    matched = np.fft.ifft2(a.conj() * b)
    gram = np.fft.ifft2(P.transpose(2, 3, 0, 1) * abs(a) ** 2)
    return matched, gram


def design(cache, path, scale):
    """Return H* P y and H* P H for bilinearly translated templates."""
    matched, gram = cache
    b, n = path.shape[:2]
    tim = np.tile(np.arange(H), n)
    pos = path.reshape(b, n * H, 2) + L // 2
    ij = np.floor(pos).astype(int)
    z, x = ij.transpose(2, 0, 1)
    u, v = (pos - ij).transpose(2, 0, 1)
    w = np.tile(scale, n)[None, :]
    z0 = np.arange(b)[:, None]
    proj = np.zeros((b, n * H), complex)
    for i, wi in enumerate([1 - u, u]):
        for j, wj in enumerate([1 - v, v]):
            proj += wi * wj * matched[z0, tim, (z + i) % L, (x + j) % L]
    G = np.zeros((b, n * H, n * H), complex)

    def shifts(u):
        a, b = u[:, :, None], u[:, None, :]
        return [(1 - a) * b, (1 - a) * (1 - b) + a * b, a * (1 - b)]

    dz = z[:, :, None] - z[:, None, :]
    dx = x[:, :, None] - x[:, None, :]
    az, ax = shifts(u), shifts(v)
    for i in range(3):
        ii = (dz + i - 1) % L
        for j in range(3):
            G += az[i] * ax[j] * gram[tim[:, None], tim[None, :], ii, (dx + j - 1) % L]
    return w * proj, G * w[:, :, None] * w[:, None, :]


def collapsed(cache, path, scale, start, anchor, theta):
    """Likelihood relative to the background, conditional mean and precision of gains."""
    b, n = anchor.shape
    z, G = design(cache, path, scale)
    delta = np.diff(path, axis=2, prepend=start[:, :, None])
    rho = transition(delta, theta)
    var = 1 - abs(rho) ** 2
    u = 1.0 / var
    diag = u.copy()
    diag[:, :, :-1] += abs(rho[:, :, 1:]) ** 2 * u[:, :, 1:]
    j = np.arange(n * H)
    G[:, j, j] += diag.reshape(b, -1)
    i = j[j % H != 0]
    sub = (-rho * u).reshape(b, -1)[:, i]
    G[:, i, i - 1] += sub
    G[:, i - 1, i] += sub.conj()
    initial = rho[:, :, 0] * anchor
    z[:, ::H] += initial * u[:, :, 0]
    mean = np.linalg.solve(G, z[..., None])[..., 0]
    logp = (z.conj() * mean).real.sum(1) - (abs(initial) ** 2 * u[:, :, 0]).sum(1)
    logp -= np.log(var).sum((1, 2)) + np.linalg.slogdet(G)[1]
    return logp, mean.reshape(b, n, H), G


def draw_gains(mean, G, rng):
    noise = (rng.normal(size=mean.shape) + 1j * rng.normal(size=mean.shape)) / np.sqrt(
        2
    )
    chol = np.linalg.cholesky(G)
    draw = np.linalg.solve(chol.conj().swapaxes(1, 2), noise.reshape(len(G), -1, 1))
    return mean + draw.reshape(mean.shape)


def bridge_residual(b, rng):
    walk = 0.48 * rng.normal(size=(b, 2, H, 2)).cumsum(2)
    return walk - walk[:, :, -1:] * np.arange(1, H + 1)[:, None] / H


def lines(start, end):
    u = np.arange(1, H + 1)[:, None] / H
    return (1 - u) * start[:, :, None] + u * end[:, :, None]


def injected(m, iq, b, seed):
    """True links and paths are simulated. Gains replay measured traces."""
    rng = np.random.default_rng(seed)
    q = np.stack([a[k : k + H + 1] for a in m["chains"] for k in range(len(a) - H)])
    gains = m["iq"][tuple(q.transpose(2, 0, 1))]
    a = gains[rng.integers(len(q), size=(b, 2))]
    anchor = np.exp(1j * rng.uniform(-np.pi, np.pi, (b, 2)))
    a = anchor[:, :, None] * a[:, :, 1:] / a[:, :, :1]
    phi = rng.uniform(0, 2 * np.pi, (b, 1))
    axis = np.concatenate([np.cos(phi), np.sin(phi)], 1)
    start = axis[:, None] * np.array([-2.0, 2.0])[:, None]
    end = axis[:, None] * np.array([-1.1, 1.1])[:, None]
    flip = rng.integers(2, size=b).astype(bool)
    path = lines(
        start, np.where(flip[:, None, None], end[:, ::-1], end)
    ) + bridge_residual(b, rng)
    # Use the same spatial atom family for inference, with a different animal's PSF.
    scale = np.array([1.3] * (H - 1) + [5.0])
    patch = windows(iq[48:]).reshape(-1, H, L, L)
    data = patch[rng.choice(len(patch), size=b, replace=False)].copy()
    from .adaptive_phase import stamp

    stamp(data, m["psf"], path, a * scale)
    return (data, start, end, anchor, scale), (flip, path, a), len(q)


def sample(cache, start, end, anchor, scale, theta, seed, burn=24, keep=56):
    """Reversible pCN update for innovations, exact binary Gibbs for endpoint order.
    Integrate over complex gains in both steps, then draw them conditionally.
    """
    rng = np.random.default_rng(seed)
    b = len(start)
    swap = rng.integers(2, size=b).astype(bool)
    line = np.stack([lines(start, end), lines(start, end[:, ::-1])], 1)
    ix = np.arange(b)
    e = bridge_residual(b, rng)
    p = np.zeros(b)
    motion = np.zeros_like(e)
    gain = np.zeros((b, 2, H), complex)
    count = 0

    def likelihood(perm, noise):
        path = line[ix, perm.astype(int)] + noise
        return collapsed(cache, path, scale, start, anchor, theta)

    ll, mu, G = likelihood(swap, e)
    for step in range(burn + keep):
        beta = 0.85 if step % 5 == 0 else 0.38
        ep = e * np.sqrt(1 - beta**2) + beta * bridge_residual(b, rng)
        alt, m, Q = likelihood(swap, ep)
        ok = np.log(rng.random(b)) < alt - ll
        count += ok.sum()
        for a, z in [(ll, alt), (mu, m), (G, Q), (e, ep)]:
            a[ok] = z[ok]
        alt, m, Q = likelihood(~swap, e)
        prob = expit(np.where(swap, ll - alt, alt - ll))
        ok = (rng.random(b) < prob) != swap
        swap ^= ok
        for a, z in [(ll, alt), (mu, m), (G, Q)]:
            a[ok] = z[ok]
        if step >= burn:
            p += prob
            motion += line[ix, swap.astype(int)] + e
            gain += mu
    return dict(
        p=p / keep,
        path=motion / keep,
        gain=gain / keep,
        accept=count / b / (burn + keep),
        last=(swap, line[ix, swap.astype(int)] + e, draw_gains(mu, G, rng)),
    )


def pilot(root, j, fits, psf, b=192, burn=24, keep=56):
    m = measured(root, j)
    iq = split_movie(np.load(root / f"iq{j}.npy"))
    obs, (y, x, a), length = injected(m, iq, b, 1000 * j + 87)
    C = covariances(iq[:48])["pooled"]
    variants = [
        ("white", "constant"),
        ("white", "motion"),
        ("level", "constant"),
        ("level", "motion"),
        ("demeaned", "motion"),
        ("colored", "motion"),
    ]
    out = dict(segments=length, scenes=b)
    raw = {}
    for mode, name in variants:
        cache = prepare(obs[0], psf, C, mode)
        draws = [
            sample(cache, *obs[1:], np.array(fits[name]), s, burn, keep)
            for s in [8701, 8702]
        ]
        p, path, gain = [
            np.mean([r[key] for r in draws], 0) for key in ["p", "path", "gain"]
        ]
        key = mode + "_" + name
        raw[key] = (p - y) ** 2
        if key == "level_motion":
            longer = [
                sample(
                    tuple([cache[0][:48], cache[1]]),
                    obs[1][:48],
                    obs[2][:48],
                    obs[3][:48],
                    obs[4],
                    np.array(fits[name]),
                    s,
                    4 * burn,
                    4 * keep,
                )
                for s in [8701, 8702]
            ]
            out["longer"] = dict(
                change=abs(np.mean([r["p"] for r in longer], 0) - p[:48]).mean(),
                disagreement=abs(longer[0]["p"] - longer[1]["p"]).mean(),
                original=abs(draws[0]["p"][:48] - draws[1]["p"][:48]).mean(),
            )
        out[key] = dict(
            accuracy=((p > 0.5) == y).mean(),
            brier=raw[key].mean(),
            gap_rmse=np.sqrt(((path[:, :, :-1] - x[:, :, :-1]) ** 2).sum(-1).mean()),
            gain_nmse=np.sum(abs(gain - a) ** 2) / np.sum(abs(a) ** 2),
            acceptance=np.mean([r["accept"] for r in draws]),
            disagreement=abs(draws[0]["p"] - draws[1]["p"]).mean(),
        )
        print(j, key, {k: round(float(v), 4) for k, v in out[key].items()}, flush=True)
    boot = np.random.default_rng(8730 + j).integers(b, size=(2000, b))
    for k, v in raw.items():
        d = raw["level_motion"] - v
        out[k]["brier_delta_full_minus_this"] = [
            d.mean(),
            *np.quantile(d[boot].mean(1), [0.025, 0.975]),
        ]
    return out


def stability(root, j, fits, psf):
    """Four times as many steps for both leading models on the same scenes."""
    m = measured(root, j)
    iq = split_movie(np.load(root / f"iq{j}.npy"))
    obs, (y, x, a), _ = injected(m, iq, 192, 1000 * j + 87)
    C = covariances(iq[:48])["pooled"]
    out = {}
    errs = {}
    for mode in ("demeaned", "level"):
        cache = prepare(obs[0], psf, C, mode)
        draws = [
            sample(cache, *obs[1:], np.array(fits["motion"]), s, 96, 224)
            for s in [8711, 8712]
        ]
        p, path, gain = [
            np.mean([r[key] for r in draws], 0) for key in ["p", "path", "gain"]
        ]
        errs[mode] = (p - y) ** 2
        out[mode] = dict(
            accuracy=((p > 0.5) == y).mean(),
            brier=errs[mode].mean(),
            gap_rmse=np.sqrt(((path[:, :, :-1] - x[:, :, :-1]) ** 2).sum(-1).mean()),
            gain_nmse=np.sum(abs(gain - a) ** 2) / np.sum(abs(a) ** 2),
            acceptance=np.mean([r["accept"] for r in draws]),
            disagreement=abs(draws[0]["p"] - draws[1]["p"]).mean(),
            reliability=[
                [float(p[idx].mean()), float(y[idx].mean())]
                for idx in np.array_split(np.argsort(p), 8)
            ],
        )
        print(j, mode, out[mode]["accuracy"], out[mode]["brier"], flush=True)
    d = errs["level"] - errs["demeaned"]
    boot = np.random.default_rng(8730 + j).integers(len(y), size=(2000, len(y)))
    out["brier_delta_level_minus_demeaned"] = [
        d.mean(),
        *np.quantile(d[boot].mean(1), [0.025, 0.975]),
    ]
    return out


def figure(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3.8))
    for i, (mouse, d) in enumerate(data["native"].items()):
        color = ["#126a73", "#c35b31"][i]
        label = f"Mouse {mouse}"
        gain = [
            1 - r["level"]["nmse"] / r["reference"]["nmse"] for r in d["field"].values()
        ]
        a.bar(
            np.arange(3) + 0.33 * (i - 0.5), gain, width=0.3, color=color, label=label
        )
        amp = d["tracks"]["moving"]
        b.bar(
            np.arange(3) + 0.33 * (i - 0.5),
            [amp[m] for m in ["carry", "constant", "motion"]],
            width=0.3,
            color=color,
        )
        st = d["stability"]
        c.bar(
            np.arange(2) + 0.33 * (i - 0.5),
            [st[m]["brier"] for m in ["demeaned", "level"]],
            width=0.3,
            color=color,
        )
    a.set_xticks(range(3), ["1 missing", "2 missing", "Next frame"])
    a.set_ylabel("Reduction in squared error")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_ylim(0, 0.27)
    b.set_xticks(range(3), ["Carry", "Fixed AR", "Motion AR"])
    b.set_ylabel("Normalized squared error")
    b.set_ylim(0, 0.29)
    c.set_xticks(range(2), ["Offset only", "Offset + covariance"])
    c.set_ylabel("Assignment Brier score")
    c.set_ylim(0, 0.26)
    c.axhline(0.25, ls="--", color="#8c95a1", lw=1)
    for ax, title in zip(
        (a, b, c),
        [
            "A   Native residual prediction",
            "B   Moving native peaks",
            "C   Two injected tracks",
        ],
    ):
        ax.set_title(
            title, loc="left", fontsize=11, fontweight="bold", pad=12, color="#173455"
        )
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
    fig.legend(
        *a.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.subplots_adjust(left=0.065, bottom=0.22, top=0.88, right=0.99, wspace=0.32)
    fig.savefig(OUT / "temporal_field.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def save(data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "temporal_field.json").write_text(json.dumps(data, allow_nan=False))
    figure(data)


def main(root):
    data = native(root)
    psf = fit(measured(root, 10))["psf"]
    for j in [11, 12]:
        group = data["native"][str(j)]
        group["pilot"] = pilot(root, j, data["parameters"], psf)
        group["stability"] = stability(root, j, data["parameters"], psf)
    save(data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
