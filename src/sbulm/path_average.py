"""Average exact block probabilities over cuts of the same sampled movie."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .block_risk import graph, partition, update
from .path_marginals import (
    scores,
    counts,
    batch,
    Bridge,
    tl,
    lc,
    scenes,
    OLD,
    REFIT,
    OUT,
)

SEED = 191800
NAMES = ["Final", "Recycle", "Intermediate", "Conditional", "Post"]


class Record:
    def __init__(self, rule):
        self.rule = rule
        self.maps = []
        self.draws = []

    def __call__(self, m, h, rng, unused):
        ids = torch.arange(h.size(1)).expand_as(h)
        groups = partition(*h.shape, graph(m, self.rule), rng)
        z, p = update(m, ids, groups, rng, True)
        # p is in current row order. Restore the persistent prefix labels.
        self.maps.append(p.gather(1, h.argsort(1)[..., None].expand_as(p)))
        nxt = h.gather(1, z)
        self.draws.append(nxt)
        return nxt, int((z != ids).any(1).sum())


def aggregate(h0, h1, rec, reverse, smooth):
    # At frame r average only cuts separating r from its fixed anchor.
    b, t, k, n = h0.shape
    identity = torch.arange(n)
    assert torch.equal(h0[:, 0], identity.expand(b, k, n))
    if smooth:
        a = torch.stack(rec.maps)
    else:
        a = (
            torch.nn.functional.one_hot(torch.stack(rec.draws), n)
            .transpose(-1, -2)
            .double()
        )
    # a[step,chain,prefix label,suffix label]
    if reverse:
        # The returned paths already use anchor labels. Undo that last relabeling.
        obs = h1[:, 1:].transpose(0, 1).reshape(t - 1, b * k, n)
        labels = rec.draws[-1].expand_as(obs).gather(2, obs)
        a = a.flip(0)
    else:
        labels = h0[:, 1:].transpose(0, 1).reshape(t - 1, b * k, n)
        a = a.transpose(-1, -2)
    a = a.cumsum(0) / torch.arange(1, t)[:, None, None, None]
    q = a.gather(2, labels[..., None].expand_as(a)).reshape(t - 1, b, k, n, n).mean(2)
    return torch.cat([torch.eye(n, dtype=q.dtype).expand(1, b, n, n), q], 0).transpose(
        0, 1
    )


class Frozen(Record):
    # Gather conditional probabilities without advancing the path. Every
    # cut therefore sees the same completed movie in both directions.
    def __call__(self, m, h, rng, unused):
        super().__call__(m, h, rng, unused)
        return h, 0


def post(y, v, h, par, rule, seed):
    rec = Frozen(rule)
    rng = torch.Generator().manual_seed(seed)
    same, _ = tl.sweep(y, v, h, par, rng, False, None, step=rec)
    assert torch.equal(h, same)
    return aggregate(h, h, rec, False, True)


def study(folder):
    assert torch.get_num_threads() == 1
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    rows = []
    for i in range(14, 20):
        y, v, end, h, par = batch(
            folder, i, SEED, torch.tensor(OLD, dtype=torch.double)
        )
        pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
        yy, vv, truth = scenes(pool, SEED + i)
        assert (
            torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
        )
        rng = torch.Generator().manual_seed(SEED + 500 + i)
        h, _ = tl.sweep(
            y,
            v,
            h,
            par,
            rng,
            False,
            torch.tensor(REFIT, dtype=torch.double),
            step=Bridge(),
        )
        row = dict(source=i, Start=scores(counts(h), truth, v), passes=[])
        acc = {}
        for j in range(4):
            prev = h
            rev = j % 2 == 0
            rec = Record(rule)
            ts = time.process_time()
            h, _ = tl.sweep(y, v, h, par, rng, rev, None, step=rec)
            kernel = time.process_time() - ts
            last = counts(h)
            mid = aggregate(prev, h, rec, rev, False)
            ts = time.process_time()
            rb = aggregate(prev, h, rec, rev, True)
            extra = time.process_time() - ts
            ts = time.process_time()
            frozen = post(y, v, h, par, rule, SEED + 3000 + 10 * i + j)
            post_cpu = time.process_time() - ts
            for z in [mid, rb, frozen]:
                for dim in [2, 3]:
                    assert (z.sum(dim) - 1).abs().max() < 1.0e-9
            stats = dict(
                kernel=kernel,
                aggregate=extra,
                post_cpu=post_cpu,
                Final=scores(last, truth, v),
            )
            for tag, z in zip(NAMES[1:], [last, mid, rb, frozen]):
                acc[tag] = acc.get(tag, 0.0) + z
                stats[tag] = scores(acc[tag] / (j + 1), truth, v)
            row["passes"].append(stats)
        rows.append(row)
        print(i, flush=True)
    save(rows, rule)


def save(rows, rule):
    summary = {}
    boot = np.random.default_rng(42).integers(6, size=(5000, 6))
    for k in ["path", "end", "early", "middle", "late", "last", "accuracy"]:
        a = {
            tag: np.array([[np.mean(s[tag][k]) for s in r["passes"]] for r in rows])
            for tag in NAMES
        }
        summary[k] = {tag: v.mean(0).tolist() for tag, v in a.items()}
        for tag in NAMES[:3]:
            d = a["Conditional"] - a[tag]
            summary[k]["conditional_minus_" + tag] = np.quantile(
                d[boot].mean(1), [0.025, 0.975], axis=0
            ).T.tolist()
        summary[k]["post_minus_Recycle"] = np.quantile(
            (a["Post"] - a["Recycle"])[boot].mean(1), [0.025, 0.975], axis=0
        ).T.tolist()
    (OUT / "path_average.json").write_text(
        json.dumps(
            dict(seed=SEED, rule=rule, summary=summary, rows=rows), allow_nan=False
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    for tag, c, mark in zip(
        NAMES,
        ["#8995a2", "#34597b", "#c17939", "#008375", "#8c457d"],
        ["s", "o", "x", "+", "1"],
    ):
        for a, k in zip(ax[:2], ["path", "end"]):
            a.plot(range(1, 5), summary[k][tag], color=c, label=tag, marker=mark)
        ax[2].plot(
            range(4),
            [summary[k][tag][-1] for k in ["early", "middle", "late", "last"]],
            color=c,
            marker=mark,
        )
    for a in ax[:2]:
        a.set(xticks=range(1, 5), xlabel="Completed sweeps", ylabel="Brier score")
    ax[2].set(
        xticks=range(4),
        xticklabels=["1–31", "32–63", "64–95", "96–127"],
        xlabel="Frame interval",
        ylabel="Brier score",
    )
    for a, title in zip(
        ax, ["A   Visible identities", "B   Final identity", "C   After four sweeps"]
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "path_average.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
