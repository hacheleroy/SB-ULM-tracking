"""Choose disjoint quartets on detections before sampling any paths."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from .group_movie import (
    ab,
    lc,
    scenes,
    stats,
    aligned,
    draw,
    compose,
    density,
    batch,
    OLD,
    REFIT,
    tl,
    Bridge,
    counts,
    scores,
    OUT,
    block,
    step as dense,
)

SEED = 256700
BUDGET = 5.0
GRID = [(1, 0.65, 8), (2, 0.65, 8), (2, 0.8, 32)]


def features(d):
    return torch.stack(
        [(30 * d[..., :2].square().sum(-1)).log1p(), d[..., 2].cos()], -1
    ).float()


def fit(folder):
    # Teacher scores evaluated only on simulated training assignments.
    rng = torch.Generator().manual_seed(327)
    X, Y = [], []
    p = json.loads((folder / "motion_fit.json").read_text())
    for i in [10, 11, 12]:
        pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
        y, v, h = scenes(pool, SEED + i)
        x, m = ab.align(y.double(), v, h)
        x, m = x.transpose(0, 1), m.transpose(0, 1)
        R = ab.sample_noise(x, m, p, rng)
        _, g = stats(x, m, R, p)
        a, b = torch.triu_indices(16, 16, 1)
        both = m[:-1, :, a] & m[:-1, :, b]
        X.append(features(x[:-1, :, a] - x[:-1, :, b])[both])
        Y.append(g.sigmoid()[both].float())
    x, y = torch.cat(X), torch.cat(Y)
    torch.manual_seed(498)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 12), torch.nn.SiLU(), torch.nn.Linear(12, 1)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    for it in range(800):
        idx = torch.randint(len(x), (2048,), generator=rng)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(x[idx]).ravel(), y[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.requires_grad_(False), dict(
        examples=len(x),
        mean=float(y.mean()),
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )


def anchors(y, v, k, n, net, policy, rng):
    # Only observations enter the draw. Each quartet uses a common anchor frame.
    B, T, N = v.shape
    b = B * k
    tick = torch.randint(T - 1, (b,), generator=rng)
    rows = torch.arange(b)
    x = y[rows // k, tick]
    ok = v[rows // k, tick]
    f = features(x[:, :, None] - x[:, None])
    if policy == "Random":
        w = torch.zeros_like(f[..., 0])
    else:
        z = net(f).squeeze(-1) if policy == "Learned" else -2 * f[..., 0]
        w = (z - z.amax((1, 2), keepdim=True)).clamp_min(-12)
        w = torch.where(ok[:, :, None] & ok[:, None], w, -12.0)
    w.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    result = []
    for _ in range(n):
        best = (
            (w - torch.empty_like(w).exponential_(generator=rng).log())
            .flatten(1)
            .argmax(1)
        )
        pair = torch.stack([best // N, best % N], 1)
        logits = w[rows[:, None], pair].logsumexp(1)
        logits.scatter_(1, pair, -torch.inf)
        rest = (
            (logits - torch.empty_like(logits).exponential_(generator=rng).log())
            .topk(2)
            .indices
        )
        chosen = torch.cat([pair, rest], 1)
        result.append(chosen)
        w[rows[:, None], chosen, :] = -torch.inf
        w[rows[:, None], :, chosen] = -torch.inf
    return tick, torch.stack(result, 1)


def labels(a, tick, sites):
    i = torch.arange(len(a))
    return a[i, tick][i[:, None, None], sites].sort(-1).values


def remap(a, ids, use):
    b, t, N = a.shape
    repl = (
        ids[:, :, None, :]
        .expand(-1, -1, t, -1)
        .gather(-1, use.transpose(0, 1).reshape(b, -1, t, 4))
    )
    src = ids.flatten(1)[:, None].expand(-1, t, -1)
    lookup = (
        torch.arange(N).expand_as(a).scatter(2, src, repl.transpose(1, 2).flatten(2))
    )
    return lookup.gather(2, a)


def step(y, v, h, p, rng, rule, net, policy):
    n, beta, width = rule
    B, t, k, N = h.shape
    tick, sites = anchors(y, v, k, n, net, policy, rng)
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(
        raw.transpose(0, 1), mask.transpose(0, 1), p, rng
    ).repeat_interleave(n, 0)
    ids = labels(a, tick, sites)
    ind = ids.flatten(1)[:, None].expand(-1, t, -1)
    x = (
        raw.gather(2, ind[..., None].expand(-1, -1, -1, 3))
        .transpose(0, 1)
        .reshape(t, -1, 4, 3)
    )
    m = mask.gather(2, ind).transpose(0, 1).reshape(t, -1, 4)
    ll, g = stats(x, m, R, p)
    z = beta * g
    events = draw(z, width, rng)
    path, inv, rev = compose(events, 4)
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
    use = torch.where(take[None, :, None], inv, torch.arange(4))
    count = (use != torch.arange(4)).any(0).sum(-1)
    out = remap(a, ids, use).view(B, k, t, N).transpose(1, 2)
    return out, [
        float(u.double().mean()) for u in (changed, take, count >= 3, count >= 4)
    ]


def trial(folder, i, rules, train, net):
    budget = 2.1 if train else BUDGET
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
            elif tag == "Dense":
                current, rate = dense(y, v, current, p, gen, rule)
            else:
                current, rate = step(
                    y, v, current, p, gen, rule, net, tag if not train else "Learned"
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
    net, fitinfo = fit(folder)
    train = [
        trial(folder, i, {str(j): r for j, r in enumerate(GRID)}, True, net)
        for i in [10, 11, 12]
    ]
    risk = [np.mean([r[str(j)][-1]["path"] for r in train]) for j in range(len(GRID))]
    rule = GRID[np.argmin(risk)]
    rules = dict(Random=rule, Close=rule, Learned=rule, Dense=(4, 0.8, 127), Block=None)
    print(risk, rules, flush=True)
    test = [trial(folder, i, rules, False, net) for i in range(14, 20)]
    summary = {
        k: {
            m: float(np.mean([r[k][-1][m] for r in test]))
            for m in ["path", "end", "accuracy", "cpu"]
        }
        for k in rules
    }
    print(summary)
    (OUT / "sparse_movie.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                fit=fitinfo,
                budget=BUDGET,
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
    plot(test, rules)


def plot(test, rules):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8), layout="constrained")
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
    for i, k in enumerate(["Random", "Close", "Learned"]):
        rate = np.mean([np.mean([u["rates"] for u in r[k]], 0) for r in test], 0)
        ax[2].bar(
            np.arange(3) + 0.26 * (i - 1),
            100 * rate[1:],
            0.25,
            label=k,
            color=colors[i],
        )
    ax[2].set(
        xticks=range(3), xticklabels=["Any", "≥ 3", "≥ 4"], ylabel="Groups changed (%)"
    )
    ax[2].legend(frameon=False)
    ax[2].set_title("C   Identities affected", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "sparse_movie.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
