"""Select a shared proposal by marginal TV and CPU cost, then stress it with gaps."""

import time, json, tempfile, itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
import matplotlib.pyplot as plt
from .crowd_transport import (
    compile_sampler,
    model,
    geometry,
    edges,
    assignment,
    sample,
    correct,
    teacher,
    paths,
    OUT,
)


def simulate(n, T, seed):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 2)) * 0.42
    v = r.normal(size=x.shape) * 0.105
    y = []
    labels = []
    for _ in range(T):
        v = 0.9 * v - 0.019 * x + 0.045 * r.normal(size=x.shape)
        x += v
        u = x + 0.022 * r.normal(size=x.shape)
        ids = r.permutation(n)
        y.append(u[ids])
        labels.append(ids)
    labels = np.array(labels)
    return np.array(y), labels[0].argsort()[labels]


def hide(ids, seed):
    # Simultaneous losses of a quarter of the bubbles, with complete frames on both sides.
    r = np.random.default_rng(seed)
    T, n = ids.shape
    missing = np.zeros((T, n), bool)
    for t in range(3, T - 3, 6):
        group = r.choice(n, n // 4, replace=False)
        sl = slice(t, t + r.integers(1, 4))
        missing[sl] = np.isin(ids[sl], group)
    return missing


def complete(obs):
    # Infer unmatched endpoints from detections alone. No true labels or hidden positions.
    y = obs.copy()
    mask = np.isnan(y[..., 0])

    def unmatched(a, b):
        keep = np.ones(len(a), bool)
        keep[linear_sum_assignment(cdist(a, b) ** 2)[0]] = False
        return a[keep]

    for start in np.where(np.diff(mask.any(1).astype(int)) == 1)[0] + 1:
        stop = start
        while mask[stop].any():
            stop += 1
        a = unmatched(y[start - 1], y[start, ~mask[start]])
        b = unmatched(y[stop], y[stop - 1, ~mask[stop - 1]])
        b = b[linear_sum_assignment(cdist(a, b) ** 2)[1]]
        for k in range(start, stop):
            y[k, mask[k]] = a + (b - a) * ((k - start + 1) / (stop - start + 1))
    return y


@torch.no_grad()
def logits(net, y, shared):
    g = geometry(torch.Tensor(y[None]))
    if not shared:
        return g[1]
    h = torch.from_numpy(assignment(g[1].numpy()))
    for j in range(4):
        z = net(edges(g, h, torch.tensor(j / 4))).squeeze(-1)
        if j < 3:
            h = torch.from_numpy(assignment(z.numpy()))
    return z


def probs(h):
    x = paths(h)[:, 1:].argsort(-1)
    k, t, n = x.shape
    # Probability of the initial identity at each detection.
    a = x + np.arange(t * n).reshape(t, n) * n
    return np.bincount(a.ravel(), minlength=t * n * n).reshape(t, n, n) / k


def tv(a, b, mask):
    return float((0.5 * np.abs(a - b).sum(-1))[mask].mean())


def evaluate(f, net, n, T, seed, gap, options, validation=False):
    data, ids = simulate(n, T, seed)
    missing = hide(ids, seed + 10000) if gap else np.zeros_like(ids, bool)
    visible = ~missing[1:]
    returns = visible & np.take_along_axis(
        np.take_along_axis(missing[:-1], ids[:-1].argsort(1), 1), ids[1:], 1
    )
    truth = np.eye(n)[ids[1:]]
    t = time.process_time()
    y = complete(np.where(missing[..., None], np.nan, data))
    prep = time.process_time() - t
    cfg = (4, 600, 96, 10) if validation else (6, 1600, 192, 14)
    draws = teacher(f, y, seed * 10, *cfg)
    p, q = [probs(x.reshape(-1, T - 1, n)) for x in np.split(draws, 2)]
    ref = (p + q) / 2

    def score(a):
        e = ((a - truth) ** 2).sum(-1)
        return dict(
            tv=tv(a, ref, visible),
            brier=float(e[visible].mean()),
            reentry=float(e[returns].mean()) if gap else None,
        )

    row = dict(
        seed=seed,
        n=n,
        gap=gap,
        hidden=int(missing.sum()),
        returns=int(returns.sum()),
        split=tv(p, q, visible),
        reference=score(ref),
        methods={},
    )
    for name, (shared, m, s, temp) in options.items():
        start = time.process_time()
        z = logits(net, y, shared) / temp
        h = sample(z.expand(m, -1, -1, -1), np.random.default_rng(seed + 3700)).numpy()
        a = probs(correct(f, y, h, seed * 100 + 1000000, s))
        ms = 1000 * (prep + time.process_time() - start)
        row["methods"][name] = dict(ms=ms, **score(a))
    return row


def select(rows, penalty):
    costs = {
        k: float(
            np.mean(
                [r["methods"][k]["tv"] + penalty * r["methods"][k]["ms"] for r in rows]
            )
        )
        for k in rows[0]["methods"]
    }
    return min(costs, key=costs.get)


def run():
    torch.set_num_threads(1)
    net = model()
    net.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in json.loads((OUT / "crowd_transport.json").read_text())[
                "weights"
            ].items()
        }
    )
    net.eval()
    options = {
        f"{m}/{s}/{t}": (True, m, s, t)
        for m, s, t in itertools.product([12, 24, 32], [4, 12, 24], [0.65, 1.15])
    }
    with tempfile.TemporaryDirectory() as d:
        f = compile_sampler(d)
        val = [
            evaluate(f, net, n, 32, 56000 + 10 * n + i, False, options, True)
            for n in [8, 16]
            for i in range(4)
        ]
        winners = {str(k): select(val, k) for k in [0, 0.002, 0.005, 0.01]}
        print(winners, flush=True)
        methods = {
            "Gibbs 16": (False, 32, 16, 1.0),
            "Shared 8": (True, 32, 8, 1.0),
            "Selected": options[winners["0.005"]],
            "Gibbs 64": (False, 32, 64, 1.0),
        }
        rows = []
        for n in (8, 16):
            for i in range(5):
                for gap in (False, True):
                    rows.append(
                        evaluate(f, net, n, 128, 57000 + 100 * n + i, gap, methods)
                    )
                    print(n, i, gap, rows[-1]["split"], flush=True)
    out = dict(
        grid=options, validation=val, winners=winners, methods=methods, rows=rows
    )
    (OUT / "gap_budget.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for j, (name, color) in enumerate(
        zip(out["methods"], ["#7c8fa6", "#cb762c", "#007868", "#624d91"])
    ):
        for i, k in enumerate(["tv", "ms", "brier"]):
            vals = [
                np.mean(
                    [
                        r["methods"][name][k]
                        for r in out["rows"]
                        if (r["n"], r["gap"]) == (n, g)
                    ]
                )
                for n in [8, 16]
                for g in [False, True]
            ]
            ax[i].bar(
                np.arange(4) + 0.2 * (j - 1.5), vals, 0.19, color=color, label=name
            )
    for a, title in zip(
        ax, ["Visible identity TV", "CPU ms per movie", "Visible identity Brier"]
    ):
        a.set(
            title=title,
            xticks=range(4),
            xticklabels=["8", "8 gaps", "16", "16 gaps"],
            xlabel="Bubbles in 128 frames",
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(OUT / "gap_budget.png", dpi=165)


if __name__ == "__main__":
    run()
