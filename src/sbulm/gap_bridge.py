"""Compare terminal weighting with sampling conditioned on future phase marks."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax, logsumexp, i0e, i1e
from scipy.optimize import brentq
import torch
import matplotlib.pyplot as plt
from .mouse_iq import SIZES, read
from .long_bridge import (
    P,
    phases,
    scenes,
    factors,
    law,
    oracle,
    features,
    fit,
    gap_filter,
    OUT,
)

COMP = np.array([[np.flatnonzero((P == q[p]).all(1))[0] for q in P] for p in P])


def marks(phi, vis, k):
    n, T = vis.shape
    last = np.where(vis[:, 0], 0, -1)
    r = i1e(k) / i0e(k)
    coef = np.array(
        [0, 0] + [brentq(lambda x: i1e(x) / i0e(x) - r**d, 0, 500) for d in range(2, T)]
    )
    score = np.zeros((n, T - 1, 6))
    for t in range(1, T):
        idx = np.where(vis[:, t] & (last >= 0) & (t - last > 1))[0]
        d = phi[idx, t][:, P] - phi[idx, last[idx]][:, None]
        score[idx, t - 1] = coef[t - last[idx], None] * (np.cos(d).sum(-1) - 3)
        last[vis[:, t]] = t
    return score


def twist(q, G, vis):
    """Doob transform on previous link and cumulative permutation since last mark."""
    n, m = q.shape[:2]
    h = np.zeros((n, 6, 6))
    Q = np.empty((m, n, 6, 6, 6))
    for t in reversed(range(m)):
        dest = np.where(vis[:, t + 1, None, None], 0, COMP[None])
        future = (
            G[:, t][:, COMP]
            + h[np.arange(n)[:, None, None], np.arange(6)[None, None, :], dest]
        )
        z = np.log(q[:, t].clip(min=1e-300))[:, :, None, :] + future[:, None]
        h = logsumexp(z, -1)
        Q[t] = np.exp(z - h[..., None])
    return Q


def sample(base, proposal, G, vis, seed=477, count=512):
    g = np.random.default_rng(seed)
    n, m = base.shape[:2]
    idx = np.arange(n)[:, None]
    state = np.zeros((n, count), int)
    cum = state.copy()
    lw = np.zeros_like(state, float)
    ids = np.broadcast_to(np.arange(3), (n, count, 3))
    for t in range(m):
        p = (
            proposal[t][idx, state, cum]
            if proposal.ndim == 5
            else proposal[:, t][idx, state]
        )
        new = (p.cumsum(-1)[..., :-1] <= g.random((*state.shape, 1))).sum(-1)
        dest = COMP[cum, new]
        den = np.take_along_axis(p, new[..., None], -1)[..., 0]
        lw += (
            np.log(base[:, t][idx, state, new].clip(min=1e-300))
            - np.log(den)
            + G[:, t][idx, dest]
        )
        ids = np.take_along_axis(P[new], ids, -1)
        state = new
        cum = np.where(vis[:, t + 1, None], 0, dest)
    w = softmax(lw, -1)
    return (np.eye(3)[ids] * w[..., None, None]).sum(1), 1 / (w**2).sum(1)


def metrics(p, ref, y, ess=None):
    out = dict(
        tv=float(abs(p - ref).sum(-1).mean() / 2),
        brier=float(((p - np.eye(3)[y]) ** 2).sum(-1).mean()),
        accuracy=float((p.argmax(-1) == y).mean()),
    )
    if ess is not None:
        out.update(
            median_ess=float(np.median(ess)), ess_q10=float(np.quantile(ess, 0.1))
        )
    return out


def evaluate(net, x, phi, y, k):
    a, vis = factors(x, phi, k, 0.4)
    base = law(a, oracle(a))
    with torch.no_grad():
        learn = law(a, net(torch.Tensor(features(x, a))).squeeze(-1).numpy())
    G = marks(phi, vis, k)
    ref = gap_filter(base, phi, vis, k)
    report = {"reference": metrics(ref, ref, y)}
    for label, q in [("terminal", learn), ("adapted", learn), ("exact", base)]:
        prop = q if label == "terminal" else twist(q, G, vis)
        p, w = sample(base, prop, G, vis)
        report[label] = metrics(p, ref, y, w)
        del prop
    return report


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    SIZES[12] = 178547026909
    pools = {}
    info = {}
    rows = {}
    for m in (10, 11, 12):
        path = folder / f"iq{m}.npy"
        if not path.exists():
            np.save(path, read(m, folder))
        pools[m], info[m] = phases(np.load(path), 3)
    print(info, flush=True)
    k = info[10]["kappa"]
    x, p, _ = scenes(np.random.default_rng(8154), 768, 24, pools[10])
    a, _ = factors(x, p, k, 0.4)
    net = fit(x, a)
    for m in [11, 12]:
        for T in (24, 64, 128):
            x, p, y = scenes(
                np.random.default_rng(9200 + T + 1000 * m), 128, T, pools[m]
            )
            row = evaluate(net, x, p, y, k)
            rows[f"{m}_{T}"] = row
            print(m, T, row, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "gap.json").write_text(
        json.dumps(dict(coherence=info, scores=rows), indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.55), layout="constrained")
    for axis, key, title, unit in zip(
        ax,
        ["median_ess", "tv", "brier"],
        ["A   Sampling efficiency", "B   Marginal error", "C   Exit identity"],
        ["Median ESS / 512", "Mean total variation", "Brier score"],
    ):
        for label, color in [
            ("terminal", "#c16436"),
            ("adapted", "#127974"),
            ("exact", "#405778"),
        ]:
            for m, style in [(11, "o-"), (12, "s--")]:
                axis.plot(
                    [24, 64, 128],
                    [rows[f"{m}_{T}"][label][key] for T in (24, 64, 128)],
                    style,
                    color=color,
                    ms=4,
                    label=label.capitalize() if m == 11 else None,
                )
        axis.set(xlabel="Frames", ylabel=unit, title=title, xticks=[24, 64, 128])
        axis.spines[["top", "right"]].set_visible(False)
    ax[0].set_yscale("log")
    ax[1].legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "gap.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
