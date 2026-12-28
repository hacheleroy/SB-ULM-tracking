"""One MH proposal per pair over the entire movie, including gaps."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .multi_time import (
    aligned,
    pair_data,
    ab,
    batch,
    OLD,
    REFIT,
    lc,
    scenes,
    counts,
    scores,
    tl,
    Bridge,
    OUT,
)
from .block_risk import graph, partition, update

SEED = 214200
GRID = [(1.0, 0.0), (0.65, -1.5), (1.0, -2.5), (1.6, -1.0), (0.9, 1.0)]
PILOT = GRID
GRID = [(1.0, 0.0, 1), (1.0, 0.0, 8), (0.65, 0.0, 8), (1.0, 1.5, 8), (0.65, 1.5, 32)]
BUDGET = 5.0
TRAIN = 2.5


def stats(x, m, R, p):
    # Full target and exact single-cut log odds for every possible switch.
    state = ab.initial(x[0], p[0])
    f, r = ab.dynamics(p), ab.dynamics(p, True)
    ll = 0.0
    left = []
    for j in range(len(x)):
        if j:
            state = ab.predict(state, f)
            left.append(state)
            k = p[3] / state[6]
            ll = ll + m[j] * (
                k * ((x[j, ..., 2] - state[5]).cos() - 1) - torch.special.i0e(k).log()
            )
            if j < len(x) - 1:
                prob = torch.where(m[j - 1], 0.92, 0.45).double()
                ll = ll + torch.where(m[j], prob, 1 - prob).log()
        state, a = ab.observe(state, x[j], m[j], R)
        ll = ll + a
    state = ab.initial(x[0], p[0])
    right = []
    for j in range(len(x) - 1, 0, -1):
        state, _ = ab.observe(ab.predict(state, r), x[j], m[j], R)
        right.append(state)

    def stack(states):
        return [torch.cat(a, 0) for a in zip(*states)]

    u = ab.joins(stack(left), stack(right[::-1]), p, True)
    g = (u[:, 0, 1] + u[:, 1, 0] - u[:, 0, 0] - u[:, 1, 1]).reshape(len(x) - 1, -1)
    # Visibility transition is absent at the forced terminal frame.
    d = m[..., 0].double() - m[..., 1].double()
    g[:-1] -= np.log((0.92 * 0.55) / (0.08 * 0.45)) * d[:-2] * d[1:-1]
    return ll.sum(-1), g


def proposal(g, rule):
    return rule[0] * g + rule[1]


def logq(z, bits):
    return torch.nn.functional.logsigmoid(torch.where(bits, z, -z)).sum(0)


def groups(z, width):
    # Include the no-switch state and pad the last block with impossible cuts.
    padded = torch.nn.functional.pad(z.T, (0, (-len(z)) % width), value=-torch.inf)
    return torch.nn.functional.pad(padded.reshape(len(z.T), -1, width), (1, 0))


def sample(z, width, rng):
    if width == 1:
        return torch.rand(z.shape, dtype=z.dtype, generator=rng) < z.sigmoid()
    a = groups(z, width)
    j = (a - torch.empty_like(a).exponential_(generator=rng).log()).argmax(2)
    return (j[..., None] == torch.arange(1, width + 1)).flatten(1).T[: len(z)]


def density(z, bits, width):
    if width == 1:
        return logq(z, bits)
    return (bits * z).sum(0) - groups(z, width).logsumexp(-1).sum(-1)


def change(x, m, bits):
    flip = torch.cat([torch.zeros_like(bits[:1]), bits]).cumsum(0) % 2 == 1
    return (
        torch.where(flip[..., None, None], x.flip(2), x),
        torch.where(flip[..., None], m.flip(2), m),
        flip,
    )


def step(y, v, h, p, rng, rule):
    b, t, k, n = h.shape
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(raw.transpose(0, 1), mask.transpose(0, 1), p, rng)
    perm = torch.rand((b * k, n), generator=rng).argsort(-1)
    x, m = pair_data(raw, mask, perm)
    R = R.repeat_interleave(n // 2, 0)
    old, g = stats(x, m, R, p)
    z = proposal(g, rule)
    width = rule[2] if len(rule) > 2 else 1
    bits = sample(z, width, rng)
    u, o, flip = change(x, m, bits)
    new, rev = stats(u, o, R, p)
    ratio = (
        new - old + density(proposal(rev, rule), bits, width) - density(z, bits, width)
    )
    take = torch.rand(len(old), dtype=z.dtype, generator=rng).log() < ratio
    do = (flip & take).T.reshape(b * k, n // 2, t).transpose(1, 2)
    ids = perm.view(b * k, 1, n // 2, 2)
    mapped = torch.where(do[..., None], ids.flip(-1), ids).flatten(2)
    lookup = mapped.gather(2, perm.argsort(-1)[:, None].expand(b * k, t, n))
    h = lookup.gather(2, a).view(b, k, t, n).transpose(1, 2)
    return h, [
        float(u.double().mean())
        for u in (bits.any(0), take & bits.any(0), take & (bits.sum(0) > 1))
    ]


def block(m, h, rng, rule):
    groups = partition(*h.shape, graph(m, rule), rng)
    ids = torch.arange(h.size(1)).expand_as(h)
    z, _ = update(m, ids, groups, rng, False)
    return h.gather(1, z), 0


def trial(folder, i, rules, budget):
    w = torch.tensor(REFIT, dtype=torch.double)
    y, v, end, h, p = batch(folder, i, SEED, torch.tensor(OLD, dtype=torch.double))
    pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
    yy, vv, truth = scenes(pool, SEED + i)
    assert torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
    h, _ = tl.sweep(
        y,
        v,
        h,
        p,
        torch.Generator().manual_seed(SEED + 500 + i),
        False,
        w,
        step=Bridge(),
    )
    partition_rule = json.loads((OUT / "block_risk.json").read_text())["training"][
        "rule"
    ]
    rows = {}
    for j in np.roll(np.arange(len(rules)), i):
        tag, rule = list(rules.items())[j]
        gen = torch.Generator().manual_seed(SEED + 1000 + i)
        current = h
        acc = 0.0
        elapsed = 0.0
        hist = []
        while elapsed < budget:
            tick = time.process_time()
            rate = None
            if tag in ["Block", "Bridge"]:
                current, _ = tl.sweep(
                    y,
                    v,
                    current,
                    p,
                    gen,
                    len(hist) % 2 == 0,
                    partition_rule if tag == "Block" else w,
                    step=block if tag == "Block" else Bridge(),
                )
            else:
                current, rate = step(y, v, current, p, gen, rule)
            acc = acc + counts(current)
            elapsed += time.process_time() - tick
            if elapsed > budget:
                break
            err = scores(acc / (len(hist) + 1), truth, v)
            hist.append(
                dict(
                    cpu=elapsed,
                    rates=rate,
                    **{k: err[k] for k in ["path", "end", "accuracy"]},
                )
            )
        assert hist
        rows[tag] = hist
    print(
        i,
        [(k, len(z), round(np.mean(z[-1]["path"]), 6)) for k, z in rows.items()],
        flush=True,
    )
    return rows


def study(folder, pilot=False):
    global SEED, GRID
    if pilot:
        SEED, GRID = 207300, PILOT
    assert torch.get_num_threads() == 1
    candidates = {str(i): w for i, w in enumerate(GRID)}
    train = [trial(folder, i, candidates, TRAIN) for i in [10, 11, 12]]
    risk = [np.mean([r[k][-1]["path"] for r in train]) for k in candidates]
    rule = GRID[int(np.argmin(risk))]
    print("Selected", rule, flush=True)
    rules = dict(Block=None, Bridge=None, Unit=GRID[0], Fitted=rule)
    test = [trial(folder, i, rules, BUDGET) for i in range(14, 20)]
    summary = {
        k: {
            m: float(np.mean([r[k][-1][m] for r in test]))
            for m in ["path", "end", "accuracy", "cpu"]
        }
        for k in rules
    }
    print(summary)
    if not pilot:
        baseline = json.loads((OUT / "movie_mh.json").read_text())
        assert baseline["seed"] == 207300
    (OUT / "movie_mh.json").write_text(
        json.dumps(
            dict(
                pilot=None if pilot else baseline,
                seed=SEED,
                budget=BUDGET,
                train_budget=TRAIN,
                grid=GRID,
                risk=risk,
                rule=rule,
                train=train,
                test=test,
                summary=summary,
            ),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    colors = ["#264969", "#278373", "#bb722f", "#814c78"]
    for a, key, title in zip(
        ax[:2], ["path", "end"], ["A   Visible identities", "B   Last frame"]
    ):
        for i, k in enumerate(rules):
            vals = [np.mean(r[k][-1][key]) for r in test]
            a.scatter(
                i + np.linspace(-0.13, 0.13, 6), vals, color=colors[i], s=22, alpha=0.72
            )
            a.plot([i - 0.26, i + 0.26], [np.mean(vals)] * 2, color=colors[i], lw=3)
        a.set(xticks=range(4), xticklabels=list(rules), ylabel="Brier score at 5 CPU s")
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for i, k in enumerate(["Unit", "Fitted"]):
        rate = np.mean([np.mean([u["rates"] for u in r[k]], 0) for r in test], 0)
        ax[2].bar(
            np.arange(3) + 0.36 * (i - 0.5),
            100 * rate,
            0.34,
            label=k,
            color=colors[i + 2],
        )
    ax[2].set(
        xticks=range(3),
        xticklabels=["Proposed", "Accepted", "Multiple"],
        ylabel="All pairs (%)",
    )
    ax[2].legend(frameon=False)
    ax[2].set_title("C   Nontrivial switches", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "movie_mh.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]), "--pilot" in sys.argv)
