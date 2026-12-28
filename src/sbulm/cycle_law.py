"""Learn a reversible distribution on disjoint cycles inside four parallel quartets."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from . import parallel_flow as pf
from .parallel_flow import (
    mt,
    OUT,
    batch,
    lc,
    scenes,
    scores,
    counts,
    tl,
    OLD,
    REFIT,
    Bridge,
)
from .block_risk import BANK, ONE, graph, partition

# Relative permutation from arrangement i to j. Type 3 = two swaps, 4 = four-cycle.
REL = (
    BANK.argsort(1)[:, None].expand(-1, 24, -1).gather(2, BANK[None].expand(24, -1, -1))
)
DIST = (REL != torch.arange(4)).sum(2)
KIND = (DIST - 1).clamp_min(0) + (
    (DIST == 4) & (REL.gather(2, REL) != torch.arange(4)).any(2)
).long()
TAGS = ["Parallel", "Block", "Fixed", "Learned"]


def table(m, x, g):
    i = torch.arange(len(m))[:, None, None]
    rows = x[i, g]
    a = m[i[..., None], rows[..., None, :], g[..., None]]
    return (a.flatten(-2) @ ONE.T).softmax(-1), rows


def transition(p, w):
    # For q_ij proportional to p_j*w_ij the MH acceptance is min(1,Z_i/Z_j).
    # All rejected mass returns to i. This function evaluates row zero.
    z = p @ w
    t = p * w[0] / torch.maximum(z, z[..., :1])
    t[..., 0] = 1 - t[..., 1:].sum(-1)
    return t.clamp_min(0)


def objective(p, w):
    z = p @ w
    flux = (
        (p[:, :, None] * p[:, None, :])
        * w
        / torch.maximum(z[:, :, None], z[:, None, :])
    )
    # Expected Hamming distance under stationary corrected transitions.
    return (flux * DIST).sum((1, 2)).mean()


def learn(m, rule):
    gen = torch.Generator().manual_seed(727)
    ids = torch.arange(16).expand(len(m), 16)
    a = graph(m, rule)
    prob = torch.cat(
        [
            table(m, ids, partition(*ids.shape, a, gen))[0].reshape(-1, 24)
            for _ in range(8)
        ]
    )
    p = prob[prob.amax(1) < 0.99999]
    raw = torch.zeros(5, dtype=m.dtype, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.08)
    for _ in range(400):
        w = (0.05 + 0.95 * raw.sigmoid())[KIND]
        idx = torch.randint(len(p), (256,), generator=gen)
        loss = -objective(p[idx], w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    wt = 0.05 + 0.95 * raw.detach().sigmoid()
    return dict(
        weights=wt.tolist(),
        ambiguous=len(p),
        total=len(prob),
        jump=[float(objective(p, w[KIND])) for w in [torch.ones_like(wt), wt]],
    )


def draw(m, x, a, rng, w):
    g = partition(*x.shape, a, rng)
    p, rows = table(m, x, g)
    if w is not None:
        p = transition(p, w)
    j = torch.multinomial(p.flatten(0, 1), 1, generator=rng).view(g.shape[:2])
    return torch.empty_like(x).scatter_(
        1, g.flatten(1), rows.gather(2, BANK[j]).flatten(1)
    )


def kernel(w):
    def step(m, h, rng, rule):
        ids = torch.arange(h.size(1)).expand_as(h)
        p = draw(m, ids, graph(m, rule), rng, w)
        return h.gather(1, p), int((p != ids).any(1).sum())

    return step


def compare(m, p, net, weights, rule, seed):
    results = {}
    for k in np.roll(TAGS, seed % 4):
        rng = torch.Generator().manual_seed(seed)
        x = torch.arange(16).expand(len(m), 16)
        acc = torch.zeros_like(p)
        cpu = 0.0
        steps = 0
        rec = results[str(k)] = {}
        while cpu < 0.4 or steps < 16:
            tick = time.process_time()
            if steps == 0:
                a = pf.balance(m) if k == "Parallel" else graph(m, rule)
            x = (
                pf.step(m, a, x, net, rng)
                if k == "Parallel"
                else draw(m, x, a, rng, weights[k])
            )
            acc.scatter_add_(1, x[:, None], m.new_ones(len(x), 1, 16))
            cpu += time.process_time() - tick
            steps += 1
            if steps == 1:
                rec["changed"] = (x != torch.arange(16)).sum(1).tolist()
            if steps in [1, 16] or cpu <= 0.4:
                err = float(mt.loss(acc / steps, p).mean())
                if steps in [1, 16]:
                    rec[str(steps)] = err
                if cpu <= 0.4:
                    rec.update(timed=err, steps=steps, cpu=cpu)
        assert "timed" in rec
    return results


def movie(folder, i, net, weights, rule):
    seed = 348201
    y, v, _, h, p = batch(folder, i, seed, torch.tensor(OLD, dtype=torch.double))
    pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
    _, _, truth = scenes(pool, seed + i)
    w = torch.tensor(REFIT, dtype=torch.double)
    h, _ = tl.sweep(
        y,
        v,
        h,
        p,
        torch.Generator().manual_seed(seed + 500 + i),
        False,
        w,
        step=Bridge(),
    )
    result = {}
    jobs = [("Parallel", pf.kernel(net, 1), w)] + [
        (tag, kernel(weights[tag]), rule) for tag in TAGS[1:]
    ]
    for j in np.roll(np.arange(len(jobs)), i):
        tag, fn, r = jobs[j]
        rng = torch.Generator().manual_seed(seed + 1000 + i)
        tick = time.process_time()
        new, _ = tl.sweep(y, v, h, p, rng, True, r, step=fn)
        pred = counts(new)
        duration = time.process_time() - tick
        result[tag] = dict(cpu=duration, **scores(pred, truth, v))
        print(i, tag, duration, np.mean(result[tag]["path"]), flush=True)
    return result


def matched(training):
    # Keep the fitted relative stay weight, remove all type selectivity.
    v = torch.tensor(training["weights"], dtype=torch.double)
    v[1:] = v[1:].mean()
    return v[KIND]


def confirmation(folder, weights, rule):
    # Independent random streams, identical draw counts and common seeds across methods.
    result = {}
    for i in range(14, 20):
        m, p = torch.load(folder / f"marginals{i}.pt", weights_only=True)[:2]
        a = graph(m, rule)
        result[i] = {}
        for tag, w in weights.items():
            runs = []
            for j in range(10):
                rng = torch.Generator().manual_seed(74010 + 100 * i + j)
                x = torch.arange(16).expand(len(m), 16)
                acc = torch.zeros_like(p)
                for _ in range(200):
                    x = draw(m, x, a, rng, w)
                    acc.scatter_add_(1, x[:, None], m.new_ones(len(x), 1, 16))
                runs.append(float(mt.loss(acc / 200, p).mean()))
            result[i][tag] = runs
    return result


def run(folder):
    torch.set_num_threads(1)

    def data(i):
        path = folder / f"marginals{i}.pt"
        if not path.exists():
            torch.save(mt.data(folder, i), path)
        return torch.load(path, weights_only=True)[:2]

    net = torch.nn.Sequential(
        torch.nn.Linear(7, 12), torch.nn.SiLU(), torch.nn.Linear(12, 1)
    )
    net.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in json.loads((OUT / "parallel_flow.json").read_text())[
                "weights"
            ].items()
        }
    )
    net.requires_grad_(False)
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    training = learn(torch.cat([data(i)[0] for i in [10, 11, 12]]), rule)
    fixed = torch.tensor([0.1, 1, 1, 1, 1], dtype=torch.double)
    weights = {
        "Block": None,
        "Fixed": fixed[KIND],
        "Learned": torch.tensor(training["weights"], dtype=torch.double)[KIND],
    }
    result = dict(training=training, cuts={}, movies={})
    print(training, flush=True)
    for i in range(14, 20):
        m, p = data(i)
        result["cuts"][i] = [
            compare(m, p, net, weights, rule, 92300 + i * 10 + j) for j in range(3)
        ]
        print(i, [r["timed"] for r in result["cuts"][i][0].values()], flush=True)
    for i in range(14, 20):
        result["movies"][i] = movie(folder, i, net, weights, rule)
    check = dict(weights)
    check["Matched"] = matched(training)
    result["confirmation"] = confirmation(folder, check, rule)
    (OUT / "cycle_law.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    colors = ["#647480", "#9e6650", "#8c5582", "#007c71", "#315d95"]
    for a, tags, src, title in [
        (
            ax[0],
            ["Block", "Fixed", "Matched", "Learned"],
            r["confirmation"],
            "A   200 updates, ten seeds",
        ),
        (ax[1], TAGS, r["cuts"], "B   400 ms per batch"),
    ]:
        for j, k in enumerate(tags):
            val = [
                np.mean(v[k]) if a is ax[0] else np.mean([s[k]["timed"] for s in v])
                for v in src.values()
            ]
            a.scatter(
                j + np.linspace(-0.11, 0.11, 6),
                val,
                color=colors[TAGS.index(k) if k in TAGS else 4],
            )
            a.hlines(np.mean(val), j - 0.24, j + 0.24, color="#343e46")
        a.set(
            xticks=range(4),
            xticklabels=tags,
            ylabel="Squared marginal error",
            yscale="log",
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for k, c in zip(TAGS, colors):
        z = list(r["movies"].values())
        ax[2].scatter(
            np.mean([v[k]["cpu"] for v in z]),
            np.mean([v[k]["path"] for v in z]),
            s=54,
            color=c,
            label=k,
        )
    ax[2].set(xlabel="CPU seconds per batch", ylabel="Visible Brier score")
    ax[2].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=4,
        fontsize=8,
    )
    ax[2].set_title("C   One reverse sweep", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "cycle_law.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
