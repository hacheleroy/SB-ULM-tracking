"""Fit path count and checkpoint pooling directly to deadline association risk."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .backward_cloud import cloud, overlap, tr, ab, tl, block, OUT, SEED, K

WIDTHS = [6, 12, 24]
BUDGETS = [4.0, 5.0, 6.0]


def terminal(p, m, rng):
    # Number of queries is distinct from the number of source particles.
    u = (torch.rand((len(p), 1), generator=rng, dtype=p.dtype) + torch.arange(m)) / m
    return torch.searchsorted(p.cumsum(1), u).clamp_max(p.size(1) - 1)


def draw(y, v, par, bank, m, rng):
    hist, p, R, _ = bank
    b, T, n = v.shape
    idx = terminal(p, m, rng)
    noise = R.gather(1, idx)
    right = ab.initial(y[:, 0, None].expand(b, m, n, 3), par[0])
    result = []
    for t in range(T - 1, -1, -1):
        left, R0, w, parent, h = hist[t]
        a = h.gather(1, idx[..., None].expand(b, m, n))
        result.append(a)
        if t <= 1:
            continue
        if t < T - 1:
            right = ab.predict(right, ab.dynamics(par, True))
        obs, ok = ab.align(
            y[:, t, None].expand(b, m, n, 3), v[:, t, None].expand(b, m, n), a
        )
        right, _ = ab.observe(right, obs, ok, noise[..., None])
        z = overlap(left, right, par, t == T - 1) + w[:, :, None]
        z.masked_fill_(R0[:, :, None] != noise[:, None], -torch.inf)
        idx = (z - torch.empty_like(z).exponential_(generator=rng).log()).argmax(1)
    return torch.stack(result[::-1], 1)


def marginal(h):
    b, t, m, n = h.shape
    p = torch.zeros((b, t, n, n), dtype=torch.double)
    return p.scatter_add_(
        3, h.transpose(2, 3), torch.full_like(h.transpose(2, 3), 1 / m, dtype=p.dtype)
    )


def recent(checkpoints, deadline):
    valid = [p for s, p in checkpoints if s <= deadline]
    if not valid:
        raise RuntimeError("Need a longer minimum budget")
    return (
        torch.stack([valid[max(0, len(valid) - 1 - j)] for j in range(3)]),
        len(valid) - 1,
    )


def train_weights(gram):
    # Simplex grid. The Gram matrix stores visible prediction residual products.
    weights = (
        np.array([[a, b, 20 - a - b] for a in range(21) for b in range(21 - a)]) / 20.0
    )
    loss = np.einsum("ki,ij,kj->k", weights, gram, weights)
    i = loss.argmin()
    return weights[i].tolist(), float(loss[i])


def measure(y, v, par, bank, i, m, rule, count=None):
    tick = time.process_time()
    seed = SEED + 900 + i
    h = draw(y, v, par, bank, m, torch.Generator().manual_seed(seed))
    rng = torch.Generator().manual_seed(seed)
    tr.index(K, len(y), bank[1], rng)
    snapshots = [(0, marginal(h))]
    snapshots[0] = (time.process_time() - tick, snapshots[0][1])
    while (
        snapshots[-1][0] <= max(BUDGETS) if count is None else len(snapshots) <= count
    ):
        h, _ = tl.sweep(y, v, h, par, rng, True, rule, step=block)
        p = marginal(h)
        snapshots.append((time.process_time() - tick, p))
    return snapshots


def data(root, i):
    par = json.loads((root / "motion_fit.json").read_text())
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    ref = json.loads((OUT / "trajectory_smc.json").read_text())
    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    net.load_state_dict({k: torch.tensor(x) for k, x in ref["weights"].items()})
    y, v, truth = tr.data(root, i, 6)
    return y, v, truth, par, cloud(y, v, par, net, SEED + 500 + i, False), rule


def group(root, i, model=None):
    y, v, truth, par, bank, rule = data(root, i)
    res = {}
    widths = WIDTHS if model is None else list(dict.fromkeys([K, model["width"]]))
    for m in np.roll(widths, i % len(widths)).tolist():
        snaps = measure(y, v, par, bank, i, m, rule)
        rec = dict(times=[s for s, p in snaps], scores=[])
        for d in BUDGETS:
            p, num = recent(snaps, d)
            row = dict(sweeps=num, last=tr.scores(p[0], truth, v))
            if model is None:
                e = p - torch.nn.functional.one_hot(truth, p.size(-1))
                mask = v.clone()
                mask[:, 0] = False
                w = mask.double() / mask.sum((1, 2), keepdim=True) / len(y)
                row["gram"] = torch.einsum("ibtna,jbtna,btn->ij", e, e, w).tolist()
            else:
                q = torch.einsum("i,ibtna->btna", p.new_tensor(model["weights"]), p)
                row["pooled"] = tr.scores(q, truth, v)
            rec["scores"].append(row)
        res[str(m)] = rec
        print(i, m, rec["times"], flush=True)
    return res


def fit(train):
    grid = {}
    for m in WIDTHS:
        g = np.mean([r["gram"] for u in train for r in u[str(m)]["scores"]], axis=0)
        weights, risk = train_weights(g)
        grid[m] = dict(width=m, weights=weights, risk=risk, last=g[0, 0])
    return min(grid.values(), key=lambda x: x["risk"]), grid


def plot(out):
    m = out["model"]["width"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for key, label, c in [
        ("last", "Final checkpoint", "#446999"),
        ("risk", "Pooled", "#00816e"),
    ]:
        ax[0].plot(
            WIDTHS, [v[key] for v in out["grid"].values()], "o-", label=label, color=c
        )
    ax[0].set(
        xticks=WIDTHS, xlabel="Backward paths", title="Training Brier across deadlines"
    )
    ax[0].legend(frameon=False, fontsize=9)
    for n, key, label, c in [
        (K, "last", "24 final", "#446999"),
        (m, "last", f"{m} final", "#bd6731"),
        (m, "pooled", f"{m} pooled", "#00816e"),
    ]:
        if n == K and c == "#bd6731":
            continue
        a = np.array(
            [
                [np.mean(d[key]["path"]) for d in r[str(n)]["scores"]]
                for r in out["test"]
            ]
        )
        ax[1].plot(BUDGETS, a.mean(0), "o-", label=label, color=c)
        if key == "pooled":
            diff = a[:, -1] - ref
        if n == K and key == "last":
            ref = a[:, -1]
    ax[1].set(
        xticks=BUDGETS, xlabel="CPU seconds per six movies", title="Held-out Brier"
    )
    ax[1].legend(frameon=False, fontsize=9)
    ax[2].bar(range(14, 20), diff, color=np.where(diff < 0, "#00816e", "#bd6731"))
    ax[2].axhline(0, color=".2", lw=0.8)
    ax[2].set(
        xlabel="Held-out IQ source", title="Brier change at 6 s (lower is better)"
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "timed_risk.png", dpi=165)


@torch.no_grad()
def sensitivity(root, out):
    """Fixed sweep comparisons for the published six-path fit, independent of CPU speed."""
    torch.set_num_threads(1)
    results = []
    for i in range(14, 20):
        y, v, truth, par, bank, rule = data(root, i)
        rec = {}
        for m, count in [(24, 2), (6, 5)]:
            seq = measure(y, v, par, bank, i, m, rule, count)
            for n in sorted({2, count}):
                p, _ = recent(seq, seq[n][0])
                q = torch.einsum(
                    "i,ibtna->btna", p.new_tensor(out["model"]["weights"]), p
                )
                rec[f"{m}x{n}"] = dict(
                    seconds=seq[n][0],
                    last=tr.scores(p[0], truth, v),
                    pooled=tr.scores(q, truth, v),
                )
        print(i, flush=True)
        results.append(rec)
    out["sensitivity"] = results
    (OUT / "timed_risk.json").write_text(json.dumps(out, allow_nan=False))


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    train = [group(root, i) for i in range(10, 13)]
    model, grid = fit(train)
    print(model, grid, flush=True)
    out = dict(
        train=train,
        grid=grid,
        model=model,
        budgets=BUDGETS,
        test=[group(root, i, model) for i in range(14, 20)],
    )
    (OUT / "timed_risk.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)
    sensitivity(root, out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
