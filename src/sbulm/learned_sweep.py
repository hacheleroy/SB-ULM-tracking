"""Learn two-sided association odds from simulated identities and measured phase blocks."""

from pathlib import Path
import json, sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from .retrospective import OUT, N, anchor, smooth, simulate, paths, phases, score

I, J = torch.triu_indices(N, N, 1)
FEATURES = ["position", "velocity", "log_variance", "phase", "log_gap"]
R = 0.065**2


def init(y):
    pos = y[:, :, :2]
    one = torch.ones_like(y[:, :, 2])
    return pos, torch.zeros_like(pos), one * R, one * 0, one * 0.12**2, y[:, :, 2], one


def advance(state, y, m, h):
    # Isotropic constant-velocity Kalman update in slot coordinates.
    x, v, p, c, q, angle, age = state
    idx = h.argsort(1)
    z = y.gather(1, idx[..., None].expand_as(y))
    ok = m.gather(1, idx)
    jitter = 0.018**2
    p, c, q = p + 2 * c + q + jitter / 4, c + q + jitter / 2, q + jitter
    a, b = ok * p / (p + R), ok * c / (p + R)
    pred = x + v
    dx = z[:, :, :2] - pred
    return (
        pred + a[..., None] * dx,
        v + b[..., None] * dx,
        (1 - a) * p,
        (1 - a) * c,
        q - b * c,
        torch.where(ok, z[:, :, 2], angle),
        torch.where(ok, 1.0, age + 1),
    )


def backward(obs, vis, h):
    state = init(obs[-1].gather(1, h[-1].argsort(1)[..., None].expand_as(obs[-1])))
    right = [None] * (len(obs) - 1) + [state]
    for t in range(len(obs) - 2, 0, -1):
        state = advance(state, obs[t], vis[t], h[t])
        right[t] = state
    return right


def features(left, right):
    def half(s):
        x, v, p, c, q, a, d = s
        return (x + 0.5 * v, v, p + c + 0.25 * q, c + 0.5 * q, q, a, d)

    x, v, p, c, q, a, d = (u.unsqueeze(2) for u in half(left))
    y, w, r, e, f, b, h = (u.unsqueeze(1) for u in half(right))
    # Reverse velocities point backwards. Condition velocity error on position.
    vx = p + r
    k = (c - e) / vx
    vv = (q + f - k.square() * vx).clamp_min(1e-7)
    delta = x - y
    velocity = v + w - k[..., None] * delta
    gap = d + h - 1
    return torch.stack(
        [
            delta.square().sum(-1) / vx,
            velocity.square().sum(-1) / vv,
            (vx * vv).log(),
            (1 - (a - b).cos()) / gap,
            gap.log(),
        ],
        -1,
    )


def gains(cost):
    # Log odds for each of 28 transpositions relative to no exchange.
    diag = cost.diagonal(dim1=1, dim2=2).transpose(1, 2)
    return diag[:, I] + diag[:, J] - cost[:, I, J] - cost[:, J, I]


def training_gains(obs, vis, ids):
    y, m, h = (z.transpose(0, 1) for z in (obs, vis, ids))
    right = backward(y, m, h)
    left = init(y[0])
    blocks = []
    for t in range(1, len(y)):
        blocks.append(gains(features(left, right[t])))
        left = advance(left, y[t], m[t], h[t])
    return torch.cat(blocks).double()


def fit(g, iq=True):
    # Ground-truth tracklets are aligned for training only. Conditional softmax
    # contrasts the correct assignment against every single suffix exchange.
    w = torch.tensor([0.4, 0.4, 1.0, 4.0, 1.0], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([1.0, 1.0, 1.0, float(iq), float(iq)])
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = g @ (w * mask)
        loss = (
            torch.logsumexp(torch.cat([z, z[:, :1] * 0], 1), 1).mean()
            + 1e-6 * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return (w.detach() * mask).float()


def choose(current, logits, rng=None):
    # Append the identity move. Each move is a bijection, including during gaps.
    z = torch.cat([logits, torch.zeros_like(logits[:, :1])], 1)
    if rng is not None:
        z = z - torch.empty_like(z).exponential_(generator=rng).log()
    a = z.argmax(1)
    keep = a == len(I)
    i, j = I[a % len(I)], J[a % len(I)]
    b = torch.arange(len(a))
    p = current.clone()
    p[b, i], p[b, j] = current[b, j], current[b, i]
    return torch.where(keep[:, None], current, p)


def sweep(obs, vis, hist, w, rng=None):
    b, T, k, n = hist.shape
    y, m = (u.repeat_interleave(k, 0).transpose(0, 1) for u in (obs, vis))
    h = hist.transpose(0, 1).reshape(T, b * k, n)
    right = backward(y, m, h)
    left = init(y[0].gather(1, h[0].argsort(1)[..., None].expand_as(y[0])))
    current = torch.arange(n).expand(b * k, n)
    seq = [h[0]]
    for t in range(1, T):
        cost = features(left, right[t]) @ w
        ordered = cost.gather(1, current[:, :, None].expand_as(cost))
        logits = gains(ordered[..., None]).squeeze(-1)
        current = choose(current, logits, rng)
        a = current.gather(1, h[t])
        seq.append(a)
        left = advance(left, y[t], m[t], a)
    return torch.stack(seq, 1).reshape(b, k, T, n).transpose(1, 2)


def correct(obs, vis, h, w, seed=None):
    rng = None if seed is None else torch.Generator().manual_seed(seed)
    f = sweep(obs, vis, h, w, rng)
    r = sweep(obs.flip(1), vis.flip(1), f.flip(1), w, rng)
    return anchor(r.flip(1))


def evaluate(hist, vis, ids):
    scores = score(hist, vis, ids)
    acc = scores.pop("scene_accuracy")
    p = torch.nn.functional.one_hot(hist[:, -1], N).float().mean(1)
    err = (
        (p - torch.nn.functional.one_hot(ids[:, -1], N))
        .square()
        .sum(-1)
        .mean(-1)
        .numpy()
    )
    assert np.isclose(err.mean(), scores["final_brier"])
    scores["confidence"] = p.amax(-1).mean().item()
    return scores, np.stack([acc, err], 1)


def interval(a, b):
    j = np.random.default_rng(72).integers(len(a), size=(4000, len(a)))
    return np.quantile((a - b)[j].mean(1), [0.025, 0.975], axis=0).T.tolist()


def main(folder):
    def pool(m):
        return phases(np.load(folder / f"iq{m}.npy"), 3)[0]

    g = training_gains(*simulate(9001, 256, 40, pool(10)))
    w, geo = fit(g), fit(g, False)
    print(w, geo, flush=True)
    gaussian = torch.tensor([0.5, 0.5, 1.0, 6.66, 0.5])
    report = dict(
        features=FEATURES, weights=w.tolist(), motion_weights=geo.tolist(), scores={}
    )
    theta = torch.Tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    for m in [11, 12, 13, 14, 15, 16]:
        iq = pool(m)
        for T in ([64, 128] if m <= 12 else [128]):
            obs, vis, ids = simulate(12000 + m * 200 + T, 32, T, iq)
            h = paths(obs, vis, theta)
            rows = {}
            for tag, method in [
                ("Forward", lambda: h),
                ("Fixed", lambda: smooth(obs, vis, h)[1]),
                ("Gaussian", lambda: correct(obs, vis, h, gaussian)),
                ("Motion", lambda: correct(obs, vis, h, geo)),
                ("Learned", lambda: correct(obs, vis, h, w)),
                ("Sampled", lambda: correct(obs, vis, h, w, 984)),
            ]:
                stats, sc = evaluate(method(), vis, ids)
                if tag == "Fixed":
                    ref = sc
                if tag != "Forward":
                    stats["accuracy_brier_delta95_vs_fixed"] = interval(sc, ref)
                if tag == "Gaussian":
                    control = sc
                if tag in ("Sampled", "Learned"):
                    stats["accuracy_brier_delta95_vs_gaussian"] = interval(sc, control)
                rows[tag] = stats
                print(
                    m,
                    T,
                    tag,
                    round(stats["final_accuracy"], 3),
                    round(stats["final_brier"], 3),
                    flush=True,
                )
            report["scores"][f"{m}_{T}"] = rows
    (OUT / "learned_sweep.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report["scores"])


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.6), layout="constrained")
    keys = [k for k in rows if k.endswith("_128")]
    for axis, metric, title in zip(
        ax,
        ["final_accuracy", "final_brier", "link_mass"],
        [
            "A   Final identity accuracy",
            "B   Final Brier score",
            "C   Correct return mass",
        ],
    ):
        for name, c, s in zip(
            ["Fixed", "Gaussian", "Motion", "Learned", "Sampled"],
            ["#475e80", "#8174c9", "#c2782d", "#007e70", "#9a4274"],
            ["o", "x", "v", "s", "D"],
        ):
            axis.plot(
                [int(k.split("_")[0]) for k in keys],
                [rows[k][name][metric] for k in keys],
                marker=s,
                markersize=8 if name == "Gaussian" else 5,
                color=c,
                label=name,
                lw=1.5,
            )
        axis.set(title=title, xlabel="IQ source (mouse)", xticks=range(11, 17))
        axis.axvline(13.5, color=".65", ls=":")
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=5,
        frameon=False,
    )
    fig.savefig(OUT / "learned_sweep.png", dpi=156)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
