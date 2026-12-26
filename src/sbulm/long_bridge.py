"""Learn backward messages on relative permutations. Hybrid IQ replay only."""

from itertools import permutations
from pathlib import Path
import json, sys
import numpy as np
from scipy.special import softmax, logsumexp, i0e, i1e
from scipy.optimize import brentq
import torch
from torch import nn
import matplotlib.pyplot as plt
from .mouse_iq import track

OUT = Path("results/long_bridge")
P = np.array(list(permutations(range(3))))
INV = P.argsort(1)
MAT = np.eye(3)[P]


def phases(movie, rank):
    tr = track(movie, rank)
    d = [np.angle(x[1:] * x[:-1].conj()) for x in tr]
    u = np.exp(1j * np.concatenate(d))
    r = u.real.mean()
    k = brentq(lambda a: i1e(a) / i0e(a) - r, 0, 500) if r > 0 else 0
    return d, dict(
        segments=len(d),
        links=len(u),
        resultant=float(abs(u.mean())),
        mean_cos=float(r),
        kappa=float(k),
    )


def scenes(g, n, T, blocks):
    # Identity labels define a synthetic scene. Randomize detection order independently.
    t = np.arange(T)[None, :, None]
    shifts = g.uniform(-2, 2, (n, 1, 1))
    v = g.uniform(0.13, 0.21, (n, 1, 1))
    x = np.sin((t + shifts - 6) * v) * np.array([-1.0, 0.0, 1.0])
    z = g.normal(0, 0.12, (n, 1, 3)) + np.sin(t * 0.15) * g.normal(0, 0.08, (n, 1, 3))
    pos = np.stack([x, z], -1) + g.normal(0, 0.12, (n, T, 3, 2))
    inc = []
    for i in range(3 * n):
        a = []
        while len(a) < T - 1:
            a.extend(blocks[g.integers(len(blocks))])
        inc.append(a[: T - 1])
    phase = (
        np.concatenate(
            [g.uniform(-np.pi, np.pi, (n, 3, 1)), np.array(inc).reshape(n, 3, T - 1)],
            -1,
        )
        .cumsum(-1)
        .transpose(0, 2, 1)
    )
    ids = g.random((n, T, 3)).argsort(-1)
    ids[:, 0] = np.arange(3)
    return (
        np.take_along_axis(pos, ids[..., None], 2),
        np.take_along_axis(phase, ids, 2),
        ids[:, -1].argsort(-1),
    )


def factors(x, phase, kappa, blank=0):
    # State j maps detections at t-1 to detections at t. Label history is unnecessary.
    v = x[:, 1:, P] - x[:, :-1, None]
    speed = -0.5 * (v**2).sum((-1, -2)) / 0.36**2
    d = phase[:, 1:, P] - phase[:, :-1, None]
    dist = np.linalg.norm(x[:, :, P[:, 0]] - x[:, :, P[:, 1]], axis=-1).min(-1)
    ok = dist >= blank
    mark = kappa * (np.cos(d).sum(-1) - 3) * (ok[:, 1:] & ok[:, :-1])[..., None]
    score = speed + mark
    a = np.broadcast_to(score[:, :, None, :], (*score.shape[:2], 6, 6)).copy()
    past = x[:, :-2, INV]
    acc = past[:, :, :, None] + x[:, 2:, None][:, :, :, P] - 2 * x[:, 1:-1, None, None]
    a[:, 1:] -= 0.5 * (acc**2).sum((-1, -2)) / 0.30**2
    return a, ok


def features(x, a):
    # Compress each future row into a few order statistics, with a second lookahead.
    costs = np.sort(a, axis=-1)
    centred = costs - costs.max(axis=(2, 3), keepdims=True)
    b = a.max(-1)
    greedy = np.take_along_axis(np.roll(b, -1, axis=1), a.argmax(-1), axis=2)
    greedy[:, -1] = 0
    greedy -= greedy.max(-1, keepdims=True)
    u = np.concatenate([centred[..., -3:], greedy[..., None]], -1)
    u = np.concatenate([u[:, 1:], np.zeros_like(u[:, :1])], 1)
    return np.log1p(np.maximum(0, -u))


def oracle(a):
    back = np.zeros(a.shape[:2] + (6,))
    for t in range(a.shape[1] - 2, -1, -1):
        m = logsumexp(a[:, t + 1] + back[:, t + 1, None], axis=-1)
        back[:, t] = m - m.max(-1, keepdims=True)
    return back


def propagate(q):
    # Joint distribution of token identity, previous permutation and current detection.
    n = len(q)
    joint = np.zeros((n, 6, 3, 3))
    joint[:, 0] = np.eye(3)
    mass = []
    for p in q.transpose(1, 0, 2, 3):
        mass.append(joint[:, :, 0].sum(-1))
        joint = (p.transpose(0, 2, 1) @ joint.reshape(n, 6, 9)).reshape(
            n, 6, 3, 3
        ) @ MAT
    return np.stack(mass, 1), joint.sum(1)


def law(a, b):
    return softmax(a + b[:, :, None], axis=-1)


def fit(x, a):
    torch.manual_seed(512)
    net = nn.Sequential(
        nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.009)
    exact = law(a, oracle(a))
    mass, _ = propagate(exact)
    h, c, target = [
        torch.tensor(y.reshape(-1, *y.shape[2:]), dtype=torch.float32)
        for y in (features(x, a), a, mass[..., None] * exact)
    ]
    for _ in range(24):
        for j in torch.randperm(len(c)).split(384):
            logits = c[j] + net(h[j]).squeeze(-1)[:, None]
            loss = -(target[j] * logits.log_softmax(-1)).sum((1, 2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def evaluate(net, x, phase, tr, k, blank):
    a, ok = factors(x, phase, k, blank)
    b = oracle(a)
    ref = law(a, b)
    mass, end = propagate(ref)
    with torch.no_grad():
        learned = net(torch.Tensor(features(x, a))).squeeze(-1).numpy()
    ans = {"visible_fraction": float(ok.mean())}
    for model, z in [
        ("local", np.zeros_like(b)),
        ("one", oracle_one(a)),
        ("learned", learned),
        ("exact", b),
    ]:
        q = law(a, z)
        _, e = propagate(q)
        kl = (
            mass[..., None] * ref * (np.log(ref.clip(1e-300)) - np.log(q.clip(1e-300)))
        ).sum((1, 2, 3))
        br = ((e - np.eye(3)[tr]) ** 2).sum(-1).mean(1)
        ans[model] = dict(
            path_kl=float(kl.mean()),
            exit_tv=float(abs(e - end).sum(-1).mean() / 2),
            brier=float(br.mean()),
            accuracy=float((e.argmax(-1) == tr).mean()),
        )
    if blank:
        ans["replay"] = sample_gap(law(a, learned), phase, ok, k, tr)
        for key, z in [("learned_sum", learned), ("exact_sum", b)]:
            prob = gap_filter(law(a, z), phase, ok, k)
            ans["replay"][key] = dict(
                brier=float(((prob - np.eye(3)[tr]) ** 2).sum(-1).mean()),
                accuracy=float((prob.argmax(-1) == tr).mean()),
            )
    return ans


def oracle_one(a):
    b = np.zeros(a.shape[:2] + (6,))
    b[:, :-1] = logsumexp(a[:, 1:], axis=-1)
    return b


def gap_filter(q, phi, visible, kappa):
    """Sum over relative permutations since the last visible frame, without sampling."""
    n = len(q)
    # back[j,l] inverts composition by the current link j to obtain new product l.
    back = np.array([[np.flatnonzero((j[P] == l).all(1))[0] for l in P] for j in P])
    state = np.zeros((n, 6, 6, 3, 3))
    state[:, 0, 0] = np.eye(3)
    old = phi[:, 0].copy()
    prev = np.where(visible[:, 0], 0, -1)
    R = i1e(kappa) / i0e(kappa)
    coef = np.array(
        [0, 0]
        + [
            brentq(lambda a: i1e(a) / i0e(a) - R**u, 0, 500)
            for u in range(2, phi.shape[1] + 1)
        ]
    )
    for t, step in enumerate(q.transpose(1, 0, 2, 3), start=1):
        state = (step.transpose(0, 2, 1) @ state.reshape(n, 6, -1)).reshape(
            n, 6, 6, 3, 3
        )
        state = state[:, np.arange(6)[:, None], back] @ MAT[:, None]
        mask = visible[:, t]
        revisit = mask & (prev >= 0) & (t - prev > 1)
        if revisit.any():
            d = phi[revisit, t][:, P] - old[revisit, None]
            scores = coef[t - prev[revisit], None] * (np.cos(d).sum(-1) - 3)
            state[revisit] *= softmax(scores, axis=1)[:, None, :, None, None]
            state[revisit] /= state[revisit, :, :, 0].sum((1, 2, 3))[
                :, None, None, None, None
            ]
        state[mask, :, 0] = state[mask].sum(2)
        state[mask, :, 1:] = 0
        old[mask] = phi[mask, t]
        prev[mask] = t
    return state.sum((1, 2))


def sample_gap(q, phi, visible, kappa, truth, count=512, seed=421):
    """Sample learned transitions and reweight the same paths across unresolved gaps."""
    rng = np.random.default_rng(seed)
    n = len(q)
    batch = np.arange(n)[:, None]
    state = np.zeros((n, count), int)
    ids = np.broadcast_to(np.arange(3), (n, count, 3)).copy()
    old = phi[:, 0].copy()[:, None, :] + np.zeros_like(ids)
    prev = np.where(visible[:, 0], 0, -1)
    logw = np.zeros((n, count))
    R = i1e(kappa) / i0e(kappa)
    coef = [0, 0] + [
        brentq(lambda a: i1e(a) / i0e(a) - R**u, 0, 500)
        for u in range(2, phi.shape[1] + 1)
    ]
    for t, step in enumerate(q.transpose(1, 0, 2, 3), start=1):
        state = (rng.random((n, count, 1)) > step.cumsum(-1)[batch, state, :-1]).sum(-1)
        ids = np.take_along_axis(P[state], ids, axis=-1)
        now = phi[:, t][np.arange(n)[:, None, None], ids]
        mask = visible[:, t]
        span = t - prev
        revisit = mask & (prev >= 0) & (span > 1)
        logw[revisit] += np.array(coef)[span[revisit], None] * (
            np.cos(now[revisit] - old[revisit]).sum(-1) - 3
        )
        old[mask] = now[mask]
        prev[mask] = t
    w = softmax(logw, axis=1)
    result = {"median_ess": float(np.median(1 / (w**2).sum(1))), "draws": count}
    for key, weights in [("base", np.ones_like(w) / count), ("gap", w)]:
        prob = np.einsum("nk,nkij->nij", weights, np.eye(3)[ids])
        result[key] = dict(
            brier=float(((prob - np.eye(3)[truth]) ** 2).sum(-1).mean()),
            accuracy=float((prob.argmax(-1) == truth).mean()),
        )
    return result


def main(folder):
    g = np.random.default_rng(8154)
    report = {"coherence": {}, "scores": {}}
    pool = {}
    for mouse in (10, 11):
        movie = np.load(folder / f"iq{mouse}.npy")
        for rank in [1, 3, 6]:
            u, s = phases(movie, rank)
            report["coherence"][f"{mouse}_{rank}"] = s
            if rank == 3:
                pool[mouse] = u
    k = report["coherence"]["10_3"]["kappa"]
    x, p, _ = scenes(g, 768, 24, pool[10])
    a, _ = factors(x, p, k, 0.4)
    net = fit(x, a)
    for T in (24, 64):
        x, p, y = scenes(g, 256, T, pool[11])
        sh = np.take_along_axis(p, g.random(p.shape).argsort(-1), 2)
        for label, marks, kap, gap in [
            ("position", p, 0, 0),
            ("full", p, k, 0),
            ("masked", p, k, 0.4),
            ("shuffled", sh, k, 0.4),
        ]:
            row = evaluate(net, x, marks, y, kap, gap)
            report["scores"][f"{T}_{label}"] = row
            print(
                T,
                label,
                row["visible_fraction"],
                [
                    (
                        m,
                        round(q["path_kl"], 3),
                        round(q["brier"], 3),
                        round(q["accuracy"], 3),
                    )
                    for m, q in row.items()
                    if m not in ("visible_fraction", "replay")
                ],
            )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    colors = ["#127773", "#cd6235", "#5f5292", "#809795"]
    for i, m in enumerate([10, 11]):
        ax[0].plot(
            [1, 3, 6],
            [r["coherence"][f"{m}_{j}"]["resultant"] for j in [1, 3, 6]],
            "o-",
            color=colors[i],
            label=f"Mouse {m}",
        )
    for i, m in enumerate(["local", "one", "learned"]):
        ax[1].bar(
            np.arange(2) + (i - 1) * 0.23,
            [r["scores"][f"{t}_masked"][m]["path_kl"] for t in [24, 64]],
            0.23,
            color=colors[i],
            label=["Local", "One step", "Learned"][i],
        )
    for i, m in enumerate(["position", "full", "masked", "gap"]):
        ax[2].bar(
            np.arange(2) + (i - 1.5) * 0.19,
            [
                (
                    r["scores"][f"{t}_{m}"]["exact"]["brier"]
                    if m != "gap"
                    else r["scores"][f"{t}_masked"]["replay"]["exact_sum"]["brier"]
                )
                for t in [24, 64]
            ],
            0.19,
            color=colors[i],
            label=["Positions", "All IQ", "Masked IQ", "Gap phase"][i],
        )
    ax[0].set(
        xticks=[1, 3, 6],
        xlabel="Removed singular modes",
        ylabel="Phase resultant",
        ylim=(0, 1.22),
    )
    ax[1].set(yscale="log", ylabel="Path KL (nats)")
    ax[2].set(ylabel="Exit Brier score", ylim=(0, 1.28))
    for j, title in enumerate(
        ["A   Measured segments", "B   Hybrid, masked IQ", "C   Exact hybrid posterior"]
    ):
        ax[j].set_title(title)
        if j:
            ax[j].set(xticks=[0, 1], xticklabels=["24 frames", "64 frames"])
        ax[j].legend(fontsize=8, ncol=2 if j != 1 else 1)
        ax[j].spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "hybrid.png", dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
