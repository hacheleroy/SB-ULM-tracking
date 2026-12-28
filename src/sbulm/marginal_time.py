"""Finite-budget training against exact conditional marginals of 16-way cuts."""

import json, sys, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from .tempered_cut import batch, tl, OUT

N = 16
COUNT = 64
BUDGET = 0.060
OLD = json.loads((OUT / "cycles.json").read_text())["pair_weights"]
REFIT = json.loads((OUT / "when_pair.json").read_text())["training"]["pair"]


@lru_cache(None)
def layers(n):
    # For every subset of k rows, enumerate its k possible last assignments.
    masks = np.arange(1 << n)
    size = np.array([i.bit_count() for i in range(1 << n)])
    index = np.zeros_like(masks)
    result = []
    for k in range(1, n + 1):
        m = masks[size == k]
        j = np.where(m[:, None] & (1 << np.arange(n)))[1].reshape(-1, k)
        src = index[m[:, None] ^ (1 << j)]
        index[m] = np.arange(len(m))
        result.append((torch.from_numpy(src), torch.from_numpy(j)))
    return result


def exact(m):
    # Forward log permanent, then reverse differentiation by edge occupancies.
    b, n, _ = m.shape
    L = m.new_zeros(b, 1)
    saved = []
    for col, (src, j) in enumerate(layers(n)):
        logw = L[:, src] + m[:, :, col][:, j]
        L = logw.logsumexp(2)
        saved.append((logw - L[:, :, None]).exp())
    mass = torch.ones_like(L)
    p = torch.zeros_like(m)
    for col in reversed(range(n)):
        src, j = layers(n)[col]
        edge = (mass[:, :, None] * saved[col]).flatten(1)
        p[:, :, col].scatter_add_(1, j.flatten().expand(b, -1), edge)
        mass = m.new_zeros(b, 1 if col == 0 else saved[col - 1].size(1))
        mass.scatter_add_(1, src.flatten().expand(b, -1), edge)
    return p


def data(folder, mouse):
    w = torch.tensor(OLD, dtype=torch.double)
    y, v, _, h, par = batch(folder, mouse, 116000, w)
    rng = torch.Generator().manual_seed(4100 + mouse)
    matrices = []
    tl.sweep(y, v, h, par, rng, False, w, matrices)
    x = torch.cat(matrices).double()
    # Ambiguity screen fixed before learning. Identity is the current assignment.
    x = x[tl.gains(x).amax(1) > -4]
    x = x[torch.randperm(len(x), generator=rng)[:COUNT]]
    assert len(x) == COUNT
    start = time.process_time()
    p = torch.cat([exact(z) for z in x.split(4)])
    elapsed = time.process_time() - start
    assert (p.sum(1) - 1).abs().max() < 1e-8 and (p.sum(2) - 1).abs().max() < 1e-8
    print(mouse, "DP", elapsed, flush=True)
    return x, p, elapsed


def walk(m, w, seed, steps=None):
    rng = torch.Generator().manual_seed(seed)
    w = m.new_tensor(w)
    start = time.process_time()
    b, n, _ = m.shape
    h = torch.arange(n).expand(b, n)
    acc = torch.zeros_like(m)
    j = 0
    while True:
        a = m.gather(1, h[:, :, None].expand_as(m))
        new, _ = tl.move(a, h, rng, w)
        acc.scatter_add_(1, new[:, None, :], m.new_ones(b, 1, n))
        elapsed = time.process_time() - start
        if steps is None and elapsed > BUDGET and j:
            # Drop the first incomplete-budget draw.
            acc.scatter_add_(1, new[:, None, :], -m.new_ones(b, 1, n))
            break
        j += 1
        h = new
        if j == steps:
            break
    return acc / j, j


def loss(p, q):
    return (p - q).square().sum(1).mean(1)


def risk(data, w, seed, repeats):
    counts = []
    rows = []
    for mouse, (x, p, _) in data.items():
        errors = []
        for r in range(repeats):
            est, n = walk(x, w, seed + 100 * mouse + r)
            counts.append(n)
            errors.append(loss(est, p))
        rows.append(torch.stack(errors).mean(0))
    return dict(
        mse=float(torch.stack(rows).mean()),
        steps=counts,
        errors=torch.stack(rows).tolist(),
    )


def learn(train):
    # Two rounds of derivative-free empirical risk minimization, common seeds.
    rng = np.random.default_rng(42)
    options = [
        OLD,
        REFIT,
        [0.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, -1.0, 0.0],
        [4.0, 1.0, 0.0],
    ]
    options += rng.uniform([0, -2, -1], [6, 2, 1], (8, 3)).tolist()
    log = []
    for rnd in range(2):
        for w in options:
            r = risk(train, w, 2000, 2)
            log.append(dict(w=w, mse=r["mse"], steps=r["steps"]))
        best = min(log, key=lambda r: r["mse"])["w"]
        options = (best + rng.normal(size=(8, 3)) * [0.6, 0.4, 0.25]).tolist()
    return dict(weights=best, search=log)


def study(folder):
    def load(i):
        path = folder / f"marginals{i}.pt"
        if not path.exists():
            torch.save(data(folder, i), path)
        return torch.load(path, weights_only=True)

    train = {i: load(i) for i in (10, 11, 12)}
    path = folder / "marginal_fit.json"
    if not path.exists():
        path.write_text(json.dumps(learn(train)))
    model = json.loads(path.read_text())
    print("fit", model["weights"], flush=True)
    held = {i: load(i) for i in range(14, 20)}
    methods = dict(
        Previous=OLD, Mobility=REFIT, Barker=[0.0, 0.0, 0.0], Learned=model["weights"]
    )
    out = dict(
        training=model, budget=BUDGET, dp_seconds=[v[2] for v in held.values()], test={}
    )
    # Interleave the four methods within every replicate to limit timing drift.
    names = list(methods)
    samples = {name: [] for name in names}
    counts = {name: [] for name in names}
    for i, (x, p, _) in held.items():
        for j in range(8):
            k = (j + i) % 4
            for name in names[k:] + names[:k]:
                est, n = walk(x, methods[name], 9000 + 100 * i + j)
                samples[name].append(loss(est, p))
                counts[name].append(n)
    for name in names:
        a = torch.stack(samples[name]).view(6, 8, COUNT).mean(1)
        out["test"][name] = dict(
            mse=float(a.mean()), errors=a.tolist(), steps=counts[name]
        )
    # Check at matched step count so that clock fluctuations cannot select the winner.
    for name, w in methods.items():
        r = out["test"][name]
        r["fixed"] = np.mean(
            [
                loss(walk(x, w, 8000 + i * 100 + j, 128)[0], p).mean().item()
                for i, (x, p, _) in held.items()
                for j in range(3)
            ]
        )
        d = (np.array(out["test"]["Learned"]["errors"]) - r["errors"]).mean(1)
        idx = np.random.default_rng(636).integers(6, size=(5000, 6))
        r["learned_minus_method_95"] = np.quantile(
            d[idx].mean(1), [0.025, 0.975]
        ).tolist()
        print(
            name,
            r["mse"],
            r["fixed"],
            np.mean(r["steps"]),
            r["learned_minus_method_95"],
            flush=True,
        )
    (OUT / "marginal_time.json").write_text(json.dumps(out, indent=2))
    plot(out)
    return out


def plot(out):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#31516e", "#bc7034", "#7b6989", "#008375"]
    for i, (name, r) in enumerate(out["test"].items()):
        ax[0].barh(i, r["mse"], color=colors[i])
        ax[1].barh(i, r["fixed"], color=colors[i])
        ax[2].plot(
            range(14, 20),
            np.mean(r["errors"], 1),
            "o-",
            label=name,
            color=colors[i],
            ms=4,
        )
    for a in ax[:2]:
        a.locator_params(axis="x", nbins=4)
        a.set(
            yticks=range(4),
            yticklabels=list(out["test"]),
            xlabel="Squared marginal error",
        )
        a.invert_yaxis()
    ax[2].set(xlabel="Source mouse", ylabel="Squared marginal error")
    ax[2].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        frameon=False,
        ncol=2,
        fontsize=8,
    )
    for a, t in zip(
        ax, ["A   60 ms per batch", "B   128 transitions", "C   60 ms by phase source"]
    ):
        a.spines[["right", "top"]].set_visible(False)
        a.set_title(t, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "marginal_time.png", dpi=165)


if __name__ == "__main__":
    assert torch.get_num_threads() == 1
    study(Path(sys.argv[1]))
