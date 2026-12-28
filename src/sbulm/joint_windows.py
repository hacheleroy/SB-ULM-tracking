"""State-dependent pair and interval selection with an orbit MH correction."""

import json, sys, time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from .multi_time import (
    aligned,
    pair_data,
    train,
    conditional,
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

SEED = 169500
TAGS = ["Uniform", "Timing", "Joint"]
ROUNDS = 4
PAIRS = torch.combinations(torch.arange(4))
M = 24


def windows(t):
    return torch.tensor([(i, d) for d in (1, 2, 4) for i in range(1, t - 2 * d)])


def cuts(w):
    return w[..., 0, None] + w[..., 1, None] * torch.arange(3)


def features(x, m, w):
    # x [group,pair,time,member,channel]. The other pairs can change under a swap.
    delta = x[..., 0, :] - x[..., 1, :]
    both = m.all(-1)
    f = torch.stack(
        [
            both * (30 * delta[..., :2].square().sum(-1)).log1p(),
            both * delta[..., 2].cos(),
            m.sum(-1),
        ],
        -1,
    ).float()
    ix = (cuts(w)[..., None] + torch.tensor([-1, 0])).flatten(-2)
    return f[
        torch.arange(len(f))[:, None, None, None],
        torch.arange(f.size(1))[None, :, None, None],
        ix[:, None],
    ].flatten(-2)


def policy(x, m, w, net, tag):
    if tag == "Uniform":
        return x.new_full((len(w), 6 * w.shape[1]), 1 / (6 * w.shape[1]))
    f = features(x[:, PAIRS].transpose(2, 3), m[:, PAIRS].transpose(2, 3), w)
    logits = net(f).squeeze(-1).double()
    if tag == "Timing":
        p = logits.softmax(-1).flatten(1) / 6
    elif tag == "Joint":
        p = logits.flatten(1).softmax(-1)
    else:
        raise ValueError(tag)
    return 0.9 * p + 0.1 / p.size(1)


def patterns(t, w):
    rel = torch.arange(t)[:, None] - w[:, 0]
    piece = (rel.clamp_min(0) // w[:, 1]).clamp_max(2)
    return ((torch.arange(8) >> piece[..., None]) & 1).bool() & (rel[..., None] >= 0)


def swap_map(pair, flip):
    g = torch.arange(len(pair))
    ids = torch.arange(4)[None, :, None].expand(len(pair), 4, flip.size(1)).clone()
    ids[g[:, None], pair] = torch.where(
        flip[:, None], pair.flip(1)[..., None], pair[..., None]
    )
    return ids


def accept(q, rev, choice):
    g = torch.arange(len(choice))
    return (rev[g, choice] / q[g, choice]).clamp_max(1)


@torch.no_grad()
def step(y, v, h, par, rng, tag, net):
    b, t, k, n = h.shape
    assert n % 4 == 0
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(raw.transpose(0, 1), mask.transpose(0, 1), par, rng)
    perm = torch.rand((b * k, n), generator=rng).argsort(-1)
    order = perm[:, None].expand_as(a)
    x = (
        raw.gather(2, order[..., None].expand_as(raw))
        .transpose(1, 2)
        .reshape(-1, 4, t, 3)
    )
    m = mask.gather(2, order).transpose(1, 2).reshape(-1, 4, t)
    g = torch.arange(len(x))
    support = windows(t)
    # Condition on this independent list, including any repeated indices.
    w = support[torch.randint(len(support), (len(g), M), generator=rng)]
    q = policy(x, m, w, net, tag)
    choice = torch.multinomial(q, 1, generator=rng).flatten()
    pair = PAIRS[choice // M]
    selected = w[g, choice % M]
    f = patterns(t, selected)
    xx = x[g[:, None], pair].permute(2, 0, 1, 3)
    mm = m[g[:, None], pair].permute(2, 0, 1)
    p = conditional(xx, mm, R.flatten().repeat_interleave(n // 4), par, f)
    state = torch.multinomial(p, 1, generator=rng).flatten()
    flip = f[:, g, state].T
    if tag == "Joint":
        ids = swap_map(pair, flip)
        rev = policy(
            x.gather(1, ids[..., None].expand_as(x)), m.gather(1, ids), w, net, tag
        )
        prob = accept(q, rev, choice)
    else:
        # The conditional clock within the chosen pair is swap-invariant.
        prob = torch.ones(len(g), dtype=q.dtype)
    take = torch.rand(len(g), dtype=q.dtype, generator=rng) < prob
    do = flip & take[:, None]
    ids = swap_map(pair, do)
    mapped = (
        perm.view(-1, 4, 1)
        .expand_as(ids)
        .gather(1, ids)
        .reshape(b * k, n, t)
        .transpose(1, 2)
    )
    lookup = mapped.gather(2, perm.argsort(-1)[:, None].expand_as(a))
    updated = lookup.gather(2, a).view(b, k, t, n).transpose(1, 2)
    return updated, dict(
        proposed=float(flip.any(-1).double().mean()),
        changed=float(do.any(-1).double().mean()),
        multi=float((do.diff(dim=1).sum(-1) > 1).double().mean()),
        span=torch.bincount(selected[:, 1], minlength=5).tolist(),
    )


def data(folder, mouse):
    y, v, end, h, par = batch(
        folder, mouse, SEED, torch.tensor(OLD, dtype=torch.double)
    )
    pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    yy, vv, truth = scenes(pool, SEED + mouse)
    assert torch.equal(yy, y) and torch.equal(vv, v) and torch.equal(end, truth[:, -1])
    return y, v, truth, h, par


def examples(folder, mouse):
    y, v, truth, h, par = data(folder, mouse)
    a, raw, mask = aligned(y, v, h)
    ids = truth.repeat_interleave(h.size(2), 0).gather(-1, a.argsort(-1))
    rng = torch.Generator().manual_seed(SEED + mouse)
    rows = []
    for j in range(3):
        perm = torch.rand((len(a), 16), generator=rng).argsort(-1)
        x, m = pair_data(raw, mask, perm)
        q = (
            ids.gather(2, perm[:, None].expand_as(ids))
            .transpose(0, 1)
            .reshape(128, -1, 2)
        )
        # Training label: a direct reciprocal ID switch at any of the three cuts.
        switch = (q[:-1] == q[1:].flip(-1)).all(-1) & m[:-1].all(-1) & m[1:].all(-1)
        support = windows(len(x))
        w = support[torch.randint(len(support), (x.size(1), 128), generator=rng)]
        f = features(x.transpose(0, 1)[:, None], m.transpose(0, 1)[:, None], w)[:, 0]
        labels = switch.T[torch.arange(len(w))[:, None, None], cuts(w) - 1].any(-1)
        rows.append((f, labels))
    return rows


def study(folder):
    assert torch.get_num_threads() == 1
    net, training = train([r for i in (10, 11, 12) for r in examples(folder, i)])
    print(training["positive"], training["windows"], flush=True)
    out = dict(seed=SEED, training=training, rows=[])
    w = torch.tensor(REFIT, dtype=torch.double)
    for i in range(14, 20):
        y, v, truth, h, par = data(folder, i)
        rng = torch.Generator().manual_seed(SEED + 1000 + i)
        h, _ = tl.sweep(y, v, h, par, rng, False, w, step=Bridge())

        def measure(z):
            return {
                k: l
                for k, l in scores(counts(z), truth, v).items()
                if k in ["path", "end", "accuracy"]
            }

        row = dict(mouse=i, Start=measure(h))
        tick = time.process_time()
        z, _ = tl.sweep(y, v, h, par, rng, True, w, step=Bridge())
        row["Sweep"] = dict(cpu=time.process_time() - tick, **measure(z))
        for tag in TAGS[i % 3 :] + TAGS[: i % 3]:
            gen = torch.Generator().manual_seed(SEED + 2000 + i)
            z = h
            logs = []
            tick = time.process_time()
            for j in range(ROUNDS):
                z, stats = step(y, v, z, par, gen, tag, net)
                logs.append(stats)
            row[tag] = dict(cpu=time.process_time() - tick, rounds=logs, **measure(z))
        out["rows"].append(row)
        print(
            i,
            [
                (tag, np.mean(row[tag]["path"]), row[tag].get("cpu"))
                for tag in ["Start", "Sweep"] + TAGS
            ],
            flush=True,
        )
    summarize(out)
    (OUT / "joint_windows.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    plot(out)


def summarize(out):
    idx = np.random.default_rng(411).integers(6, size=(5000, 6))
    rows = out["rows"]
    out["summary"] = {}
    for tag in ["Start", "Sweep"] + TAGS:
        r = {
            k: float(np.mean([row[tag][k] for row in rows]))
            for k in ["path", "end", "accuracy"]
        }
        if tag != "Start":
            r["cpu"] = float(np.mean([row[tag]["cpu"] for row in rows]))
        if tag in TAGS:
            for k in ["changed", "multi", "proposed"]:
                r[k] = float(
                    np.mean([s[k] for row in rows for s in row[tag]["rounds"]])
                )
            r["spans"] = np.sum(
                [s["span"] for row in rows for s in row[tag]["rounds"]], axis=0
            ).tolist()
        for metric in ["path", "end"]:
            d = np.array(
                [
                    np.mean(row["Joint"][metric]) - np.mean(row[tag][metric])
                    for row in rows
                ]
            )
            r[metric + "_joint_minus_ci"] = np.quantile(
                d[idx].mean(1), [0.025, 0.975]
            ).tolist()
        out["summary"][tag] = r


def plot(out):
    s = out["summary"]
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#667586", "#355977", "#bf7633", "#9279a2", "#008375"]
    for i, tag in enumerate(TAGS):
        for j, k in enumerate(["changed", "multi"]):
            ax[0].bar(
                j + 0.23 * (i - 1),
                100 * s[tag][k],
                0.22,
                color=colors[i + 2],
                label=tag if j == 0 else None,
            )
    ax[0].set(
        xticks=[0, 1], xticklabels=["Any", "Multiple cuts"], ylabel="Groups changed (%)"
    )
    for a, k in zip(ax[1:], ["path", "end"]):
        for i, tag in enumerate(list(s)[1:]):
            a.barh(i, s["Start"][k] - s[tag][k], color=colors[i + 1])
        a.set(
            yticks=range(4),
            yticklabels=list(s)[1:],
            xlabel="Brier reduction from start",
        )
        a.axvline(0, color="k", lw=0.8)
        a.invert_yaxis()
    for a, t in zip(
        ax, ["A   Joint exchanges", "B   Visible detections", "C   Final identity"]
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(t, loc="left", weight="bold", fontsize=11)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "joint_windows.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
