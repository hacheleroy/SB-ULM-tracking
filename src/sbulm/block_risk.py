"""Learn an invariant four-way partition rule from exact finite-time marginal risk."""

import itertools, json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from . import marginal_time as mt

BANK = torch.tensor(list(itertools.permutations(range(4))))
ONE = torch.nn.functional.one_hot(BANK, 4).flatten(1).double()
BUDGET = 0.060


def graph(m, rule):
    # Row relabeling leaves suffix affinity invariant.
    scale, depth, strength = rule
    if not strength:
        return None
    a = m * scale
    for _ in range(depth):
        a = a.log_softmax(2).log_softmax(1)
    u = a.log_softmax(1).mul(0.5).exp()
    return strength * (u.transpose(1, 2) @ u)


def partition(b, n, g, rng):
    if g is None:
        return torch.rand((b, n), generator=rng).argsort(1).view(b, -1, 4)
    rand = torch.rand((b, n), generator=rng)
    jitter = -torch.empty(b, n // 4, n, dtype=g.dtype).exponential_(generator=rng).log()
    used = torch.zeros((b, n), dtype=torch.bool)
    sets = []
    for j in range(n // 4 - 1):
        pivot = rand.masked_fill(used, -1).argmax(1)
        z = g[torch.arange(b), pivot] + jitter[:, j]
        z.scatter_(1, pivot[:, None], torch.inf)
        ids = z.masked_fill(used, -torch.inf).topk(4).indices
        sets.append(ids)
        used.scatter_(1, ids, True)
    sets.append(used.long().topk(4, largest=False).indices)
    return torch.stack(sets, 1)


def update(m, h, groups, rng, rb):
    # h maps suffix columns to assigned prefix rows. Freeze the set of rows per group.
    i = torch.arange(len(m))[:, None, None]
    rows = h[i, groups]
    a = m[i[..., None], rows[..., None, :], groups[..., None]]
    logits = a.flatten(-2) @ ONE.T
    p = logits.softmax(-1)
    j = torch.multinomial(p.flatten(0, 1), 1, generator=rng).view(groups.shape[:2])
    new = torch.empty_like(h)
    new[i, groups] = rows.gather(2, BANK[j])
    mass = None
    if rb:
        mass = torch.zeros_like(m)
        mass[i[..., None], rows[..., None, :], groups[..., None]] = (p @ ONE).view_as(a)
    return new, mass


def walk(m, rule, seed, rb=True, steps=None):
    rng = torch.Generator().manual_seed(seed)
    tick = time.process_time()
    b, n, _ = m.shape
    h = torch.arange(n).expand(b, n)
    g = graph(m, rule)
    total = torch.zeros_like(m)
    j = 0
    while True:
        groups = partition(b, n, g, rng)
        h, p = update(m, h, groups, rng, rb)
        if rb:
            next_total = total + p
        else:
            next_total = total.scatter_add(1, h[:, None, :], m.new_ones(b, 1, n))
        if steps is None and time.process_time() - tick > BUDGET:
            if j == 0:
                raise RuntimeError("no complete draw")
            break
        total = next_total
        j += 1
        if steps == j:
            break
    return total / j, j


def learn(data):
    trials = [[1, 0, 0]] + [
        [s, d, w] for s in [0.15, 1.0] for d in [0, 4] for w in [2, 6, 14]
    ]
    rows = []
    for j in range(3):
        for i in np.roll(np.arange(len(trials)), 4 * j):
            for mouse, (x, p, _) in data.items():
                a, n = walk(x, trials[i], 2400 + 100 * mouse + j)
                rows.append(
                    dict(
                        rule=trials[i],
                        source=mouse,
                        rep=j,
                        loss=float(mt.loss(a, p).mean()),
                        count=n,
                    )
                )
    risk = [np.mean([r["loss"] for r in rows if r["rule"] == t]) for t in trials]
    return dict(rule=trials[np.argmin(risk)], candidates=trials, risk=risk, rows=rows)


def study(folder):
    assert torch.get_num_threads() == 1

    def load(i):
        path = folder / f"marginals{i}.pt"
        if not path.exists():
            torch.save(mt.data(folder, i), path)
        return torch.load(path, weights_only=True)

    train = {i: load(i) for i in [10, 11, 12]}
    held = {i: load(i) for i in range(14, 20)}
    learned = learn(train)
    print(learned["rule"], learned["risk"], flush=True)
    pair = json.loads((mt.OUT / "marginal_time.json").read_text())["training"][
        "weights"
    ]
    methods = {
        "Pair": lambda x, s, n: mt.walk(x, pair, s, n),
        "Random": lambda x, s, n: walk(x, [1, 0, 0], s, True, n),
        "Draw": lambda x, s, n: walk(x, learned["rule"], s, False, n),
        "Learned": lambda x, s, n: walk(x, learned["rule"], s, True, n),
    }
    rows = []
    for i, (x, p, _) in held.items():
        for j in range(8):
            for k in np.roll(list(methods), i + j):
                seed = 81000 + 100 * i + j
                q, num = methods[k](x, seed, None)
                fixed = methods[k](x, seed, 32)[0]
                rows.append(
                    dict(
                        source=i,
                        rep=j,
                        method=str(k),
                        draws=num,
                        loss=mt.loss(q, p).tolist(),
                        fixed=mt.loss(fixed, p).tolist(),
                    )
                )
        print(i, flush=True)
    summary = {}
    for k in methods:
        q = [r for r in rows if r["method"] == k]
        summary[k] = {
            name: np.mean([r[name] for r in q]) for name in ["loss", "fixed", "draws"]
        }
        summary[k]["by_source"] = [
            np.mean([r["loss"] for r in q if r["source"] == i]) for i in held
        ]
    for k, v in summary.items():
        d = np.array(summary["Learned"]["by_source"]) - v["by_source"]
        v["learned_minus_ci"] = np.quantile(
            d[np.random.default_rng(42).integers(6, size=(5000, 6))].mean(1),
            [0.025, 0.975],
        ).tolist()
    out = dict(training=learned, pair=pair, summary=summary, rows=rows)
    plot(summary)
    transfer(folder, out)


def plot(s):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#394e6b", "#8c9ca3", "#bf7633", "#008375"]
    for i, (k, r) in enumerate(s.items()):
        for a, name in zip(ax[:2], ["loss", "fixed"]):
            a.bar(i, r[name], color=colors[i], label=k)
            a.set(xticks=range(4), xticklabels=list(s), ylabel="Squared marginal error")
            a.tick_params(labelsize=9)
        ax[2].plot(range(14, 20), r["by_source"], "o-", color=colors[i], label=k)
    ax[2].set(xlabel="Phase source", ylabel="Squared marginal error")
    for a, title in zip(
        ax, ["A   60 ms per batch", "B   32 transitions", "C   60 ms by source"]
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(mt.OUT / "block_risk.png", dpi=165)


def transfer(folder, out):
    from .path_marginals import counts, scores, Bridge, scenes, lc, OLD, REFIT

    w = torch.tensor(REFIT, dtype=torch.double)
    rule = out["training"]["rule"]
    seed = 180700

    def block(m, h, rng, unused):
        identity = torch.arange(h.size(1)).expand_as(h)
        groups = partition(*h.shape, graph(m, rule), rng)
        z, _ = update(m, identity, groups, rng, False)
        return h.gather(1, z), int((z != identity).any(1).sum())

    rows = []
    for i in range(14, 20):
        y, v, end, h, par = mt.batch(
            folder, i, seed, torch.tensor(OLD, dtype=torch.double)
        )
        pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
        yy, vv, truth = scenes(pool, seed + i)
        assert (
            torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
        )
        rng = torch.Generator().manual_seed(seed + 500 + i)
        h, _ = mt.tl.sweep(y, v, h, par, rng, False, w, step=Bridge())
        row = dict(source=i, Start=scores(counts(h), truth, v))
        methods = [("Sweep", Bridge()), ("Block", block)]
        for tag, kernel in methods[:: 1 if i % 2 else -1]:
            rng.manual_seed(seed + 700 + i)
            tick = time.process_time()
            a, _ = mt.tl.sweep(y, v, h, par, rng, True, w, step=kernel)
            row[tag] = dict(
                cpu=time.process_time() - tick, **scores(counts(a), truth, v)
            )
        rows.append(row)
        print(i, flush=True)
    out["transfer"] = rows
    compact(out)


def compact(out):
    # Store batch means for each repetition and a per-cut mean over repetitions.
    for k, v in out["summary"].items():
        v["per_cut"] = [
            np.mean(
                [
                    r["loss"]
                    for r in out["rows"]
                    if r["source"] == i and r["method"] == k
                ],
                axis=0,
            ).tolist()
            for i in range(14, 20)
        ]
    for row in out["rows"]:
        for name in ("fixed", "loss"):
            row[name] = float(np.mean(row[name]))
    (mt.OUT / "block_risk.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    study(Path(sys.argv[1]))
