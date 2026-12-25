"""Distil backward messages and integrate uncertain echo persistence."""

from pathlib import Path
import json
import numpy as np
from scipy.special import softmax, logsumexp
import torch
from torch import nn
import matplotlib.pyplot as plt
from .three_bubbles import run, fit, update, PERMS, F, Q
from .prefix_bridge import law, transitions, draw, empirical
from .simulation import MultiSlotCrossingConfig, simulate_multislot_crossing
from .iq_crossing import templates, simulate, covariance, NOISE, evaluate, CASES

OUT = Path("results/learn_bridge")
GRID = np.array([0, 0.5, 0.85, 0.98])


def enrich(obs, sigma, t, after, cov, x):
    c = cov.copy()
    residuals = []
    for j in [1, 2]:
        c = F @ c @ F.T + Q
        pos = after[..., 0, :, :] + j * after[..., 1, :, :]
        diff = (obs[:, t + j][:, None, None, PERMS] - pos[..., None, :, :]) / np.sqrt(
            c[0, 0] + sigma**2
        )
        w = softmax(-0.5 * (diff**2).sum((-2, -1)), axis=-1)
        residuals.append((w[..., None, None] * diff).sum(-3))
    # Alignment of innovations tests whether the separate forecasts agree.
    a, b = residuals
    extra = [
        (a * b).sum((-2, -1)),
        ((a - b) ** 2).sum((-2, -1)),
        np.full(x.shape[:-1], sigma * 4),
        np.full(x.shape[:-1], t - 1),
    ]
    return np.concatenate([x, np.stack(extra, -1)], -1)


def features(obs, sigma):
    # For each possible child, predict two unordered sets separately.
    state = np.stack([obs[:, 0], np.zeros_like(obs[:, 0])], 1)[:, None]
    cov = np.diag([sigma**2, 0.6**2])
    for t in (1, 2):
        after, cov, x = update(state, cov, obs, t, sigma**2, 2)
        yield enrich(obs, sigma, t, after, cov, x)
        state = after.reshape(len(obs), -1, 2, 3, 2)


def cohort(seed, n, sigma, sep):
    cfg = MultiSlotCrossingConfig(localization_std=sigma, central_separation=sep)
    return np.stack(
        [
            simulate_multislot_crossing(cfg, seed=i)[1].detections
            for i in range(seed, seed + n)
        ]
    )


def prepare(obs, sigma):
    lp, x = run(obs, sigma)
    xs = list(features(obs, sigma))
    return lp, x, xs


def tensors(xs):
    a = torch.tensor(xs, dtype=torch.float32)
    f = torch.asinh(a / 3)
    return torch.cat([f, f.mean(-2, keepdim=True).expand_as(f)], -1)


def train():
    rows = []
    mass = []
    allx = []
    allp = []
    for j, s in enumerate([0.12, 0.24]):
        lp, x, xs = prepare(cohort(731000 + 1000 * j, 384, s, 0.12), s)
        allp.append(lp)
        allx.append(x)
        for f in xs:
            rows.append(f.reshape(-1, 6, 7))
            mass.append(
                np.exp(lp)
                .reshape(len(f), -1, 6, 1296 // (f.shape[1] * 6))
                .sum(-1)
                .reshape(-1, 6)
            )
    w = fit(np.vstack(allp), [np.concatenate(z) for z in zip(*allx)])
    raw = np.vstack(rows)
    X = tensors(raw)
    Y = torch.tensor(np.vstack(mass), dtype=torch.float32)
    prior = torch.tensor(raw[..., :3] @ w, dtype=torch.float32)
    torch.manual_seed(803)
    net = nn.Sequential(
        nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.004)
    for epoch in range(55):
        for i in torch.randperm(len(Y)).split(256):
            logs = (prior[i] + net(X[i]).squeeze(-1)).log_softmax(-1)
            loss = -(logs * Y[i]).sum(-1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
    return net.eval(), w


@torch.no_grad()
def audit(net, w, s, sep, seed):
    lp, x, xs = prepare(cohort(seed, 128, s, sep), s)
    p = np.exp(lp)
    e = [a[..., 0] for a in x]
    k = transitions(e, 1)
    linear = [softmax(f @ w, -1) for f in x]
    learned = k.copy()
    for i, f in enumerate(xs):
        learned[i] = softmax(f[..., :3] @ w + net(tensors(f)).squeeze(-1).numpy(), -1)
    methods = {
        "local": transitions(e, 0),
        "linear": linear,
        "linear_tail": linear[:2] + k[2:],
        "network": learned,
        "two": transitions(e, 2),
        "exact": transitions(e, 3),
    }
    rows = {}
    errors = {}
    for name, kernels in methods.items():
        q = law(kernels)
        errors[name] = 0.5 * abs(p - q).sum(-1)
        ids = draw(kernels, seed + 987, 128)
        rows[name] = dict(
            tv=float(errors[name].mean()),
            sample=empirical(ids, p, q, False),
            weighted=empirical(ids, p, q, True),
        )
    delta = errors["network"] - errors["linear_tail"]
    rows["paired_delta"] = np.quantile(
        np.random.default_rng(42).choice(delta, (4000, len(delta))).mean(1),
        [0.025, 0.975],
    ).tolist()
    return rows


def joint(g, y, grid=GRID):
    # Noise-only constants cancel. Retain the r-dependent prior determinant.
    gram = np.einsum("htbp,htcp,ts->htbsc", g, g, np.eye(9)).reshape(len(g), 18, 18)
    z = (
        np.einsum("htbp,ntp->hntb", g, y, optimize=True).reshape(len(g), len(y), 18)
        / NOISE**2
    )
    ll = []
    for r in grid:
        c = covariance(r)
        k = np.linalg.inv(c) + gram / NOISE**2
        ll.append(
            (
                (z.conj() * (z @ np.linalg.inv(k))).sum(-1).real
                - np.linalg.slogdet(k)[1][:, None]
                - np.linalg.slogdet(c)[1]
            ).T
        )
    return softmax(np.stack(ll, 1), axis=(1, 2))


def iq():
    pos, g = templates()
    ids = np.random.default_rng(742111).integers(50, size=384)
    rows = {}
    for j, r in enumerate([0.0, 0.3, 0.5, 0.7, 0.85, 0.93, 0.98]):
        y = simulate(g, ids, r, 745100 + j)
        q = joint(g, y)
        d = {
            "unknown": q.sum(1),
            "fixed": q[:, -1] / q[:, -1].sum(-1, keepdims=True),
            "known": joint(g, y, [r])[:, 0],
        }
        rows[r] = {k: evaluate(p, ids, pos) for k, p in d.items()}
        rows[r]["mean_weights"] = q.sum(-1).mean(0).tolist()
    return rows


def main():
    torch.set_num_threads(1)
    net, w = train()
    rows = {
        k: audit(net, w, s, d, 737000 + 500 * j)
        for j, (k, s, d) in enumerate(
            [
                ("offset", 0.12, 0.12),
                ("simultaneous", 0.12, 0.0),
                ("noisy", 0.24, 0.0),
                ("shift", 0.36, 0.0),
            ]
        )
    }
    echo = iq()
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(
                linear=w.tolist(),
                paths=rows,
                columns=["tv", "missing_mass", "ess"],
                iq=echo,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for k, r in rows.items():
        print(
            k,
            [round(m["tv"], 4) for m in r.values() if isinstance(m, dict)],
            r["paired_delta"],
        )
    for k, r in echo.items():
        print(k, [round(r[m]["brier"], 4) for m in ["unknown", "fixed", "known"]])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for k, label, c in [
        ("linear_tail", "Linear + exact tail", "#a3855c"),
        ("network", "Learned bridge", "#006d77"),
        ("two", "Joint lookahead", "#c55036"),
        ("exact", "Exact draws", "#656481"),
    ]:
        for j in range(2):
            if k == "exact" and j == 0:
                continue
            ax[j].plot(
                [0.12, 0.24, 0.36],
                [
                    rows[r][k]["weighted"][0] if j else rows[r][k]["tv"]
                    for r in ("simultaneous", "noisy", "shift")
                ],
                "o-",
                label=label,
                color=c,
                ms=4,
            )
    for a, title in zip(ax[:2], ["A   Before sampling", "B   128 weighted draws"]):
        a.set(
            title=title,
            ylabel="Mean total variation",
            xticks=[0.12, 0.24, 0.36],
            xlabel="Localization noise SD",
        )
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=7)
    for name, label, c in [
        ("fixed", "Fixed at 0.98", "#c55036"),
        ("known", "Known", "#a3855c"),
        ("unknown", "Marginalized", "#006d77"),
    ]:
        ax[2].plot(
            list(echo),
            [v[name]["brier"] for v in echo.values()],
            "o-",
            label=label,
            color=c,
            ms=4,
        )
    ax[2].axhline(0.25, ls=":", lw=1, c="#777")
    ax[2].set(
        title="C   Two bubbles in IQ",
        xlabel="Amplitude correlation",
        ylabel="Exit Brier score",
    )
    ax[2].legend(fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "learned.png", dpi=155)


if __name__ == "__main__":
    main()


@torch.no_grad()
def propose(net, w, obs, sigma, count, seed):
    """Sample visited prefixes only. Returns path indices and importance weights."""
    g = np.random.default_rng(seed)
    n = len(obs)
    if obs.shape[1:] != (5, 3, 2):
        raise ValueError("Expected five frames of three points")
    state = np.stack([obs[:, 0], np.zeros_like(obs[:, 0])], 1)[:, None]
    cov = np.diag([sigma**2, 0.6**2])
    ids = np.zeros((n, count), int)
    lw = np.zeros_like(ids, float)
    for t in range(1, 5):
        after, cov, x = update(state, cov, obs, t, sigma**2, 2)
        if t < 3:
            f = enrich(obs, sigma, t, after, cov, x)
            logits = x @ w + net(tensors(f)).squeeze(-1).numpy()
        else:
            logits = x[..., 0] + x[..., 1]
        lq = logits - logsumexp(logits, -1, keepdims=True)
        a = (g.random((n, count, 1)) > np.exp(lq).cumsum(-1)[..., :-1]).sum(-1)
        ix = (np.arange(n)[:, None], 0 if t == 1 else np.arange(count), a)
        state = after[ix]
        lw += x[..., 0][ix] - lq[ix]
        ids = ids * 6 + a
    return ids, softmax(lw, -1)
