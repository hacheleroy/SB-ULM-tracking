"""Whole trajectories for groups of four or eight with noncommuting switches."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .movie_mh import (
    aligned,
    ab,
    tl,
    OUT,
    OLD,
    REFIT,
    scenes,
    batch,
    lc,
    Bridge,
    counts,
    scores,
    step as pair,
    block,
    groups,
)

SEED = 231400
GRID = [(n, b, w) for n in (4, 8) for b, w in ((0.65, 8), (1.0, 32), (0.8, 127))]
TRAIN = 2.2
BUDGET = 5.0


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

    # Pair log odds at every cut from a single pair of message passes.
    n = x.shape[2]
    i, j = torch.triu_indices(n, n, 1)
    g = []
    for a, b in zip(
        zip(*(v.split(8192) for v in stack(left))),
        zip(*(v.split(8192) for v in stack(right[::-1]))),
    ):
        u = ab.joins(a, b, p, True)
        g.append(u[:, i, j] + u[:, j, i] - u[:, i, i] - u[:, j, j])
    g = torch.cat(g).reshape(len(x) - 1, len(R), -1)
    d = m[..., i].double() - m[..., j].double()
    g[:-1] -= np.log((0.92 * 0.55) / (0.08 * 0.45)) * d[:-2] * d[1:-1]
    return ll.sum(-1), g


def density(z, events, width):
    # events: 0 means no change, 1..E index an unordered transposition.
    a = groups(z.permute(0, 2, 1).flatten(0, 1), width * z.size(2))
    val = torch.nn.functional.pad(z, (1, 0)).gather(-1, events[..., None]).squeeze(-1)
    return val.sum(0) - a.logsumexp(-1).sum(-1)


def draw(z, width, rng):
    t, b, e = z.shape
    a = groups(z.permute(0, 2, 1).flatten(0, 1), width * e)
    j = (a - torch.empty_like(a).exponential_(generator=rng).log()).argmax(2) - 1
    u = torch.arange(width)
    return (
        torch.where(j[..., None] // e == u, (j[..., None] % e) + 1, 0).flatten(1).T[:t]
    )


def compose(events, n):
    # P_t maps new track indices to old ones. P_t = S_t P_{t-1}.
    # The inverse movie uses P_{t-1}^{-1} S_t P_{t-1} at the same time.
    i, j = torch.triu_indices(n, n, 1)
    bank = torch.arange(n).repeat(len(i) + 1, 1)
    ix = torch.arange(1, len(i) + 1)
    bank[ix, i], bank[ix, j] = j, i
    code = torch.zeros((n, n), dtype=torch.long)
    code[i, j] = ix
    code[j, i] = ix
    path = [bank[0].expand(events.size(1), -1)]
    for s in bank[events]:
        path.append(s.gather(1, path[-1]))
    path = torch.stack(path)
    inv = path.argsort(-1)
    ix = (events - 1).clamp_min(0)
    a = inv[:-1].gather(-1, i[ix][..., None]).squeeze(-1)
    b = inv[:-1].gather(-1, j[ix][..., None]).squeeze(-1)
    return path, inv, torch.where(events > 0, code[a, b], 0)


def step(y, v, h, p, rng, rule):
    n, beta, width = rule
    B, t, k, N = h.shape
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(raw.transpose(0, 1), mask.transpose(0, 1), p, rng)
    perm = torch.rand((B * k, N), generator=rng).argsort(-1)
    ids = perm[:, None].expand_as(a)
    x = (
        raw.gather(2, ids[..., None].expand_as(raw))
        .transpose(0, 1)
        .reshape(t, -1, n, 3)
    )
    m = mask.gather(2, ids).transpose(0, 1).reshape(t, -1, n)
    R = R.repeat_interleave(N // n, 0)
    ll, g = stats(x, m, R, p)
    z = beta * g
    events = draw(z, width, rng)
    path, inv, rev = compose(events, n)
    changed = events.any(0)
    take = changed.clone()
    if changed.any():
        q = path[:, changed]
        u = x[:, changed].gather(2, q[..., None].expand(-1, -1, -1, 3))
        o = m[:, changed].gather(2, q)
        new, rg = stats(u, o, R[changed], p)
        ratio = (
            new
            - ll[changed]
            + density(beta * rg, rev[:, changed], width)
            - density(z[:, changed], events[:, changed], width)
        )
        take[changed] = torch.rand(len(new), dtype=z.dtype, generator=rng).log() < ratio
    use = torch.where(take[None, :, None], inv, torch.arange(n))
    count = (use != torch.arange(n)).any(0).sum(-1)
    mapped = (
        perm.reshape(1, -1, n)
        .expand(t, -1, n)
        .gather(2, use)
        .reshape(t, -1, N)
        .transpose(0, 1)
    )
    lookup = mapped.gather(2, perm.argsort(-1)[:, None].expand_as(a))
    out = lookup.gather(2, a).view(B, k, t, N).transpose(1, 2)
    return out, [
        float(u.double().mean()) for u in (changed, take, count >= 3, count >= 4)
    ]


def trial(folder, i, rules, train):
    budget = TRAIN if train else BUDGET
    y, v, end, h, p = batch(folder, i, SEED, torch.tensor(OLD, dtype=torch.double))
    pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
    yy, vv, truth = scenes(pool, SEED + i)
    assert torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
    if train:
        y, v, h, truth = [q[:3] for q in (y, v, h, truth)]
    w = torch.tensor(REFIT, dtype=torch.double)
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
                current, rate = (pair if tag == "Pair" else step)(
                    y, v, current, p, gen, rule
                )
            acc = acc + counts(current)
            elapsed += time.process_time() - tick
            if elapsed > budget and hist:
                break
            err = scores(acc / (len(hist) + 1), truth, v)
            hist.append(
                dict(
                    cpu=elapsed,
                    rates=rate,
                    **{k: err[k] for k in ["path", "end", "accuracy"]},
                )
            )
        rows[tag] = hist
        print(
            i,
            tag,
            len(hist),
            round(hist[-1]["cpu"], 3),
            round(np.mean(hist[-1]["path"]), 6),
            flush=True,
        )
    return rows


def study(folder):
    torch.set_num_threads(1)
    train = [
        trial(folder, i, {str(j): r for j, r in enumerate(GRID)}, True)
        for i in [10, 11, 12]
    ]
    risk = [np.mean([r[str(j)][-1]["path"] for r in train]) for j in range(len(GRID))]
    rules = dict(
        Pair=(0.65, 0.0, 8),
        Four=GRID[np.argmin(risk[:3])],
        Eight=GRID[3 + np.argmin(risk[3:])],
        Bridge=None,
        Block=None,
    )
    print(rules, flush=True)
    test = [trial(folder, i, rules, False) for i in range(14, 20)]
    summary = {
        k: {
            m: float(np.mean([r[k][-1][m] for r in test]))
            for m in ["path", "end", "accuracy", "cpu"]
        }
        for k in rules
    }
    print(summary)
    (OUT / "group_movie.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                budget=BUDGET,
                train_budget=TRAIN,
                grid=GRID,
                risk=risk,
                rules=rules,
                train=train,
                test=test,
                summary=summary,
            ),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.8), layout="constrained")
    colors = ["#9a735e", "#0c8278", "#35568b", "#864878", "#6b7783"]
    for a, key, title in zip(
        ax[:2], ["path", "end"], ["A   Visible identities", "B   Last frame"]
    ):
        for i, k in enumerate(rules):
            vals = [np.mean(r[k][-1][key]) for r in test]
            a.scatter(
                i + np.linspace(-0.13, 0.13, 6), vals, color=colors[i], s=22, alpha=0.72
            )
            a.plot([i - 0.26, i + 0.26], [np.mean(vals)] * 2, color=colors[i], lw=3)
        a.set(xticks=range(5), xticklabels=list(rules), ylabel="Brier score")
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for i, k in enumerate(["Four", "Eight"]):
        rate = np.mean([np.mean([u["rates"] for u in r[k]], 0) for r in test], 0)
        ax[2].bar(
            np.arange(3) + 0.36 * (i - 0.5),
            100 * rate[1:],
            0.34,
            label=k,
            color=colors[i + 1],
        )
    ax[2].set(
        xticks=range(3), xticklabels=["Any", "≥ 3", "≥ 4"], ylabel="Groups changed (%)"
    )
    ax[2].legend(frameon=False)
    ax[2].set_title("C   Identities affected", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "group_movie.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
