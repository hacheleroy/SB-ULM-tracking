"""Fit a reversible multi-cut cycle law to whole-movie identity marginals."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .multi_time import (
    aligned,
    pair_data,
    conditional,
    ab,
    OLD,
    REFIT,
    OUT,
    batch,
    lc,
    scenes,
    counts,
    scores,
    tl,
    Bridge,
)
from .movie_mh import block

SEED = 390105
BANK = torch.arange(8)
XOR = BANK[:, None] ^ BANK[None, :]
BITS = ((BANK[:, None] >> torch.arange(3)) & 1).bool()


def cuts(x, m, rng):
    # Invariant under every relabeling within the pair, separately at each time.
    d = (x[:, :, 0, :2] - x[:, :, 1, :2]).square().sum(-1)
    cost = torch.where(m.all(2), torch.log1p(30 * d), 3.0)
    z = -1.5 * (cost[1:] + cost[:-1])
    return (z - torch.empty_like(z).exponential_(generator=rng).log()).topk(
        3, dim=0
    ).indices.sort(0).values.T + 1


def orbit(t, c):
    part = (torch.arange(t)[:, None, None] >= c[None]).sum(2)
    return torch.nn.functional.pad(BITS, (1, 0)).T[part]


def features(p, c, t):
    length = torch.diff(torch.nn.functional.pad(c, (0, 1), value=t), dim=1).double() / t
    b = BITS.double()
    duration = length @ b.T
    changes = torch.diff(torch.nn.functional.pad(b, (1, 0)), dim=1).abs().sum(1)
    return torch.stack(
        [
            b[:, 0].expand_as(p),
            b[:, 1].expand_as(p),
            b[:, 2].expand_as(p),
            changes.expand_as(p) / 3,
            duration,
            (1 - p.square().sum(1, keepdim=True)).expand_as(p),
        ],
        2,
    )


def law(p, f, net):
    if net is None:
        return p
    if isinstance(net, float):
        w = torch.ones_like(p)
        w[:, 0] = net
    else:
        w = 0.02 + 0.98 * net(f).squeeze(2).sigmoid()
    z = (w[:, XOR] * p[:, None, :]).sum(2)
    off = (w * p / torch.maximum(z, z[:, :1]))[:, 1:]
    return torch.cat([1 - off.sum(1, keepdim=True), off], 1).clamp_min(0)


def construct(y, v, h, par, rng):
    b, t, k, n = h.shape
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(raw.transpose(0, 1), mask.transpose(0, 1), par, rng)
    perm = torch.rand((b * k, n), generator=rng).argsort(1)
    x, m = pair_data(raw, mask, perm)
    c = cuts(x, m, rng)
    flip = orbit(t, c)
    p = conditional(x, m, R.flatten().repeat_interleave(n // 2), par, flip)
    ids = perm.view(b * k, n // 2, 2)
    partner = ids.flip(2).flatten(1).gather(1, perm.argsort(1))
    alt = partner[:, None].expand_as(a).gather(2, a).view(b, k, t, n)
    idx = perm.argsort(1)[:, None, :].expand_as(a).gather(2, a) // 2
    return dict(
        p=p,
        f=features(p, c, t),
        flip=flip.transpose(0, 1),
        idx=idx.view(b, k, t, n),
        a=a.view(b, k, t, n),
        alt=alt,
    )


def evaluate(q, state, v, truth):
    # Conditional mean and exact trace variance of 12 independent one-step draws.
    a = state["a"]
    b, k, t, n = a.shape
    prob = (
        (q[:, None, :] * state["flip"])
        .sum(2)
        .view(b, k, n // 2, t)
        .transpose(2, 3)
        .gather(3, state["idx"])
    )
    out = q.new_zeros(b, t, n, n)
    for ids, w in [(a, 1 - prob), (state["alt"], prob)]:
        out = out.scatter_add(3, ids.permute(0, 2, 3, 1), w.permute(0, 2, 3, 1) / k)
    var = (2 * prob * (1 - prob)).sum(1) / k**2
    error = (out - torch.nn.functional.one_hot(truth, n)).square().sum(-1)

    def mean(x):
        return (x[:, 1:] * v[:, 1:]).sum((1, 2)) / v[:, 1:].sum((1, 2))

    return out, mean(error + var), mean(var)


def subset(data, i, b):
    return {
        k: (
            x.reshape(b, -1, *x.shape[1:])[i]
            if k in ["p", "f", "flip"]
            else x[i : i + 1]
        )
        for k, x in data.items()
    }


def train(examples):
    torch.manual_seed(1945)
    net = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 1)).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    rng = np.random.default_rng(601)
    records = []
    for epoch in range(10):
        losses = []
        for index in rng.permutation(len(examples) * 12):
            i, j = divmod(int(index), 12)
            data, v, y = examples[i]
            state = subset(data, j, len(y))
            q = law(state["p"], state["f"], net)
            loss = evaluate(q, state, v[j : j + 1], y[j : j + 1])[1].mean()
            opt.zero_grad()
            (1000 * loss).backward()
            opt.step()
            losses.append(loss.item())
        records.append(np.mean(losses))
    return net.requires_grad_(False), records


def prepare(folder, i):
    y, v, end, h, par = batch(folder, i, SEED, torch.tensor(OLD, dtype=torch.double))
    pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
    yy, vv, truth = scenes(pool, SEED + i)
    assert torch.equal(y, yy) and torch.equal(v, vv) and torch.equal(end, truth[:, -1])
    h, _ = tl.sweep(
        y,
        v,
        h,
        par,
        torch.Generator().manual_seed(SEED + 500 + i),
        False,
        torch.tensor(REFIT, dtype=torch.double),
        step=Bridge(),
    )
    t = time.process_time()
    state = construct(y, v, h, par, torch.Generator().manual_seed(SEED + 1000 + i))
    elapsed = time.process_time() - t
    print(i, elapsed, flush=True)
    return state, v, truth, y, h, par, elapsed


def draw(s, q, rng):
    ix = torch.multinomial(q, 1, generator=rng).flatten()
    b, k, t, n = s["a"].shape
    flip = (
        s["flip"][torch.arange(len(ix)), :, ix].reshape(b, k, n // 2, t).transpose(2, 3)
    )
    change = flip.gather(3, s["idx"])
    return torch.where(change, s["alt"], s["a"]).transpose(1, 2)


def repeat(i, s, v, truth, y, par, base, net):
    result = {}
    methods = [("Gibbs", None), ("Fixed", 0.1), ("Learned", net)]
    for tag, w in methods[i % 3 :] + methods[: i % 3]:
        rng = torch.Generator().manual_seed(SEED + 1700 + i)
        tick = time.process_time()
        state = s
        for r in range(3):
            if r:
                state = construct(y, v, h, par, rng)
            q = law(state["p"], state["f"], w)
            h = draw(state, q, rng)
        pred = counts(h)
        result[tag] = dict(
            cpu=base + time.process_time() - tick, **scores(pred, truth, v)
        )
    return result


def study(folder):
    examples = [prepare(folder, i)[:3] for i in [10, 11, 12]]
    net, curve = train(examples)
    result = dict(
        seed=SEED,
        curve=curve,
        weights={k: v.tolist() for k, v in net.state_dict().items()},
        rows=[],
    )
    del examples
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    for i in range(14, 20):
        s, v, truth, y, h, par, base = prepare(folder, i)
        rec = dict(source=i, Start=scores(counts(h), truth, v))
        for tag, w in [("Gibbs", None), ("Fixed", 0.1), ("Learned", net)]:
            tick = time.process_time()
            q = law(s["p"], s["f"], w)
            pred, expected, var = evaluate(q, s, v, truth)
            dt = time.process_time() - tick
            many = (
                torch.diff(torch.nn.functional.pad(BITS.double(), (1, 0)), dim=1)
                .abs()
                .sum(1)
                > 1
            )
            rec[tag] = dict(
                **scores(pred, truth, v),
                expected=expected.tolist(),
                variance=var.tolist(),
                cpu=base + dt,
                multi=float(q[:, many].sum(1).mean()),
                move=float(1 - q[:, 0].mean()),
            )
        tick = time.process_time()
        z, _ = tl.sweep(
            y,
            v,
            h,
            par,
            torch.Generator().manual_seed(SEED + 1500 + i),
            True,
            rule,
            step=block,
        )
        rec["Sweep"] = dict(
            cpu=time.process_time() - tick, **scores(counts(z), truth, v)
        )
        rec["three"] = repeat(i, s, v, truth, y, par, base, net)
        result["rows"].append(rec)
        print(
            i,
            [
                np.mean(rec[k]["path"])
                for k in ["Start", "Gibbs", "Fixed", "Learned", "Sweep"]
            ],
            flush=True,
        )
    (OUT / "path_cycles.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    rows = result["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Start", "Gibbs", "Fixed", "Learned", "Sweep"],
            ["#687887", "#ac622c", "#926191", "#00796d", "#36579a"],
        )
    ):
        a = [row[tag] for row in rows]
        ax[0].plot(
            [1, 2, 3, 4],
            [np.mean([r[k] for r in a]) for k in ["early", "middle", "late", "last"]],
            color=c,
            label=tag,
            marker="o",
            ms=4,
        )
        if 0 < j < 4:
            for b, key in zip(ax[1:], ["expected", "path"]):
                diff = [
                    np.mean(np.subtract(row[tag][key], row["Start"]["path"]))
                    for row in rows
                ]
                b.scatter(j + np.linspace(-0.11, 0.11, 6), diff, color=c)
                b.hlines(np.mean(diff), j - 0.24, j + 0.24, color="#343e46")
    ax[0].set(
        xticks=[1, 2, 3, 4], xlabel="Quarter of sequence", ylabel="Visible Brier score"
    )
    for a in ax[1:]:
        a.set(
            xticks=[1, 2, 3],
            xticklabels=["Gibbs", "Fixed", "Learned"],
            ylabel="Brier change from start",
        )
        a.axhline(0, color="#687887", ls=":")
    for a, title in zip(
        ax,
        ["A   Identity marginals", "B   Expected draw score", "C   Conditional mean"],
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "path_cycles.png", dpi=165)


if __name__ == "__main__":
    torch.set_num_threads(1)
    study(Path(sys.argv[1]))
