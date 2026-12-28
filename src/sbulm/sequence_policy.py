"""Sequence-conditioned particle allocation, quartet selection and stopping."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .timed_risk import data, draw, marginal, SEED, tr, tl, block, OUT, K
from .block_risk import graph, partition, update

LIMIT = {4: 7, 6: 5, 8: 4}
WEIGHTS = [0.60, 0.25, 0.15]
ACTIONS = [(m, q, n) for m in LIMIT for q in (4, 2) for n in range(3, LIMIT[m] + 1)]


def focus(m, h, rng, rule):
    # Rank disjoint suffix quartets by ambiguity, invariant to prefix row order.
    g = graph(m, rule)
    groups = partition(*h.shape, g, rng)
    b = torch.arange(len(h))[:, None, None, None]
    affinity = g[b, groups[..., None], groups[:, :, None, :]].sum((-1, -2))
    take = affinity.topk(2).indices
    active = groups.gather(1, take[..., None].expand(-1, -1, 4))
    ids = torch.arange(h.size(1)).expand_as(h)
    z, _ = update(m, ids, active, rng, False)
    keep = torch.zeros_like(h, dtype=torch.bool).scatter_(1, active.flatten(1), True)
    return h.gather(1, torch.where(keep, z, ids)), 0


def features(y, v, bank):
    # Geometric proximity, missing detections, local link ambiguity, filter collapse.
    d = torch.cdist(y[..., :2], y[..., :2])
    d.masked_fill_(
        torch.eye(d.size(-1), dtype=torch.bool) | ~v[:, :, None, :], torch.inf
    )
    close = d.min(-1).values
    dist = torch.cdist(y[:, :-1, :, :2], y[:, 1:, :, :2])
    a = dist.masked_fill(~v[:, 1:, None, :], torch.inf).topk(2, largest=False).values
    ambiguity = torch.nan_to_num((-(a[..., 1] - a[..., 0]) / 0.12).exp())
    return torch.stack(
        [
            ((close < 0.25) & v).double().mean((1, 2)),
            1 - v.double().mean((1, 2)),
            (ambiguity * v[:, :-1]).mean((1, 2)),
            bank[3].double() / v.size(1),
        ],
        1,
    ).numpy()


@torch.no_grad()
def table(root, i):
    torch.set_num_threads(1)
    y, v, truth, par, bank, rule = data(root, i)
    x = features(y, v, bank)
    scores = {}
    for m in LIMIT:
        tick = time.process_time()
        start = draw(y, v, par, bank, m, torch.Generator().manual_seed(SEED + 900 + i))
        initial = time.process_time() - tick
        for q in [4, 2]:
            rng = torch.Generator().manual_seed(SEED + 900 + i)
            tr.index(K, len(y), bank[1], rng)
            h = start
            hist = []
            cost = initial
            for n in range(1, LIMIT[m] + 1):
                tick = time.process_time()
                h, _ = tl.sweep(
                    y, v, h, par, rng, True, rule, step=block if q == 4 else focus
                )
                hist.append(marginal(h))
                cost += time.process_time() - tick
                if n >= 3:
                    p = sum(w * r for w, r in zip(WEIGHTS, hist[::-1]))
                    s = tr.scores(p, truth, v)
                    scores[m, q, n] = dict(
                        seconds=cost,
                        path=s["path"],
                        accuracy=s["accuracy"],
                        end=s["end"],
                    )
        print(i, m, flush=True)
    return dict(source=i, features=x.tolist(), scores=[scores[k] for k in ACTIONS])


def unpack(rows):
    x = np.concatenate([r["features"] for r in rows])

    def values(k):
        return np.concatenate([np.array([s[k] for s in r["scores"]]).T for r in rows])

    return x, values("path"), values("accuracy"), values("end")


def effort(actions):
    # Equivalent whole-path passes. Charge half the per-pass work to common
    # state recursion and half to the number of updated blocks.
    return np.array([m * (1 + n * (0.5 + q / 8)) for m, q, n in actions])


def fit(x, y):
    # Learn excess risk relative to the movie's average to remove difficulty.
    center = x.mean(0)
    scale = x.std(0).clip(1.0e-6)
    z = (x - center) / scale
    loss = y - y.mean(1, keepdims=True)
    coef = np.linalg.solve(z.T @ z + len(x) * np.eye(z.shape[1]), z.T @ loss)
    intercept = loss.mean(0) + 0.0007 * effort(ACTIONS)
    return dict(
        center=center.tolist(),
        scale=scale.tolist(),
        coef=coef.tolist(),
        intercept=intercept.tolist(),
    )


def choose(model, x):
    z = (x - model["center"]) / model["scale"]
    return np.argmin(z @ model["coef"] + model["intercept"], axis=1)


def summarize(rows, model):
    x, y, a, e = unpack(rows)
    j = choose(model, x)
    fixed = np.full(len(x), np.argmin(model["intercept"]))
    last = np.full(len(x), ACTIONS.index((6, 4, 5)))
    rng = np.random.default_rng(5353)
    idx = np.arange(len(x))
    perm = np.array([y[idx, rng.permutation(j)].mean() for _ in range(2000)])
    out = dict(
        random_mean=float(perm.mean()),
        random_sd=float(perm.std()),
        random_le=float((1 + (perm <= y[idx, j].mean()).sum()) / (1 + len(perm))),
        methods={},
    )
    for key, c in [("Previous", last), ("Fixed", fixed), ("Policy", j)]:
        out["methods"][key] = dict(
            action=c.tolist(),
            path=y[idx, c].tolist(),
            accuracy=a[idx, c].tolist(),
            end=e[idx, c].tolist(),
            effort=effort(ACTIONS)[c].tolist(),
        )
    return out


def report(root):
    def load(i):
        return json.loads((root / f"policy_{i}.json").read_text())

    train = [load(i) for i in [10, 11, 12]]
    model = fit(*unpack(train)[:2])
    test = [load(i) for i in range(14, 20)]
    out = dict(
        actions=ACTIONS,
        model=model,
        train=train,
        test=test,
        summary=summarize(test, model),
    )
    (OUT / "sequence_policy.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    results = out["summary"]["methods"]
    m, q, n = np.array([ACTIONS[j] for j in results["Policy"]["action"]]).T
    for v, c in [(4, "#446999"), (2, "#00816e")]:
        for a, b in sorted(set(zip(m, n))):
            k = int(((m == a) & (n == b) & (q == v)).sum())
            if k:
                ax[0].scatter(a + (v - 3) * 0.22, b, s=380, c=c)
                ax[0].text(
                    a + (v - 3) * 0.22,
                    b,
                    str(k),
                    ha="center",
                    va="center",
                    color="white",
                )
        ax[0].scatter([], [], c=c, label=f"{v} quartets")
    ax[0].set(
        xlim=(3.25, 8.75),
        ylim=(2.6, 7.5),
        xticks=[4, 6, 8],
        yticks=range(3, 8),
        xlabel="Backward paths",
        ylabel="Sweeps",
        title="A   Movies per action",
    )
    ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    for key, c in zip(results, ["#446999", "#be662e", "#00816e"]):
        s = results[key]
        ax[1].plot(
            range(14, 20),
            np.reshape(s["path"], (6, 6)).mean(1),
            "o-",
            label=key,
            color=c,
        )
    ax[1].set(xlabel="Held-out IQ source", title="B   Identity Brier")
    ax[1].legend(frameon=False, fontsize=8)
    d = np.array(results["Policy"]["path"]) - results["Fixed"]["path"]
    ax[2].bar(
        np.arange(36), np.sort(d), color=np.where(np.sort(d) <= 0, "#00816e", "#be662e")
    )
    ax[2].axhline(0, color=".2", lw=0.8)
    ax[2].set(title="C   Policy minus fixed Brier", xlabel="Movies ranked by change")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "sequence_policy.png", dpi=165)


def subset(bank, ix):
    hist, p, R, count = bank
    return (
        [
            (
                None if a is None else tuple(u[ix] for u in a),
                None if r is None else r[ix],
                None if w is None else w[ix],
                j[ix],
                h[ix],
            )
            for a, r, w, j, h in hist
        ],
        p[ix],
        R[ix],
        count[ix],
    )


@torch.no_grad()
def dispatch(y, v, par, bank, rule, model, seed):
    # Execute only assigned actions. Batching fragmentation counts toward CPU cost.
    start = time.process_time()
    ids = (
        choose(model, features(y, v, bank))
        if model is not None
        else np.full(len(v), ACTIONS.index((6, 4, 5)))
    )
    out = torch.empty((*v.shape, v.size(-1)), dtype=y.dtype)
    for j in np.unique(ids):
        ix = torch.as_tensor(np.flatnonzero(ids == j))
        m, q, n = ACTIONS[j]
        rng = torch.Generator().manual_seed(seed + int(j))
        h = draw(y[ix], v[ix], par, subset(bank, ix), m, rng)
        hist = []
        for k in range(n):
            h, _ = tl.sweep(
                y[ix], v[ix], h, par, rng, True, rule, step=block if q == 4 else focus
            )
            if k >= n - 3:
                hist.append(marginal(h))
        out[ix] = sum(w * r for w, r in zip(WEIGHTS, hist[::-1]))
    return out, time.process_time() - start, ids.tolist()


def replay(root, i):
    torch.set_num_threads(1)
    model = json.loads((OUT / "sequence_policy.json").read_text())["model"]
    y, v, truth, par, bank, rule = data(root, i)
    result = {}
    for tag in (["Previous", "Policy"] if i % 2 else ["Policy", "Previous"]):
        p, s, j = dispatch(
            y, v, par, bank, rule, model if tag == "Policy" else None, SEED + 5000 + i
        )
        result[tag] = dict(seconds=s, action=j, **tr.scores(p, truth, v))
        print(i, tag, s, flush=True)
    (root / f"dispatch_{i}.json").write_text(json.dumps(result, allow_nan=False))


def merge(root):
    path = OUT / "sequence_policy.json"
    out = json.loads(path.read_text())
    out["dispatch"] = [
        json.loads((root / f"dispatch_{i}.json").read_text()) for i in range(14, 20)
    ]
    assert (
        sum([r["Policy"]["action"] for r in out["dispatch"]], [])
        == out["summary"]["methods"]["Policy"]["action"]
    )
    path.write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for i in [10, 11, 12, *range(14, 20)]:
        (root / f"policy_{i}.json").write_text(
            json.dumps(table(root, i), allow_nan=False)
        )
    report(root)
    for i in range(14, 20):
        replay(root, i)
    merge(root)
