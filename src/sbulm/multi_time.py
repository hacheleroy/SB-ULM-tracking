"""Learn a swap-invariant clock for joint three-cut Gibbs transitions."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .path_marginals import (
    counts,
    scores,
    OLD,
    REFIT,
    OUT,
    batch,
    Bridge,
    tl,
    lc,
    scenes,
)
from . import association_bridge as ab

SEED = 157300
TAGS = ["Uniform", "Proximity", "Learned"]
ROUNDS = 3


def aligned(y, v, h):
    b, t, k, n = h.shape
    a = h.transpose(1, 2).reshape(b * k, t, n)
    raw, mask = ab.align(
        y.repeat_interleave(k, 0).double(), v.repeat_interleave(k, 0), a
    )
    return a, raw, mask


def pair_data(raw, mask, perm):
    # [chain, time, identity] to [time, independent pair, member]
    b, t, n = mask.shape
    idx = perm[:, None, :].expand(b, t, n)
    x = raw.gather(2, idx[..., None].expand_as(raw))
    m = mask.gather(2, idx)
    return x.transpose(0, 1).reshape(t, -1, 2, 3), m.transpose(0, 1).reshape(t, -1, 2)


def features(x, m):
    # The unordered observations of the chosen pair are unchanged by every move.
    both = m.all(-1)
    delta = x[:, :, 0] - x[:, :, 1]
    d = (delta[:, :, :2].square().sum(-1) * 30).log1p()
    f = torch.stack([both * d, both * delta[:, :, 2].cos(), m.sum(-1).double()], -1)
    return f.transpose(0, 1).unfold(1, 6, 1).flatten(2).float()


def train(examples):
    torch.manual_seed(75)
    feat = torch.cat([f.flatten(0, 1) for f, y in examples])
    y = torch.cat([q.flatten() for f, q in examples])
    pos = torch.where(y)[0]
    neg = torch.where(~y)[0]
    net = nn.Sequential(nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for it in range(500):
        idx = torch.cat([p[torch.randint(len(p), (256,))] for p in (pos, neg)])
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(feat[idx])[:, 0], y[idx].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, dict(
        positive=len(pos),
        windows=len(y),
        state={k: v.tolist() for k, v in net.state_dict().items()},
    )


def weights(f, net, policy):
    if policy == "Uniform":
        return torch.ones_like(f[:, :, 0]) / f.shape[1]
    if policy == "Learned":
        score = net(f)[:, :, 0]
    else:
        d = f[:, :, :6]
        count = f[:, :, 12:]
        score = -2 * torch.where(count == 2, d, 5.0).amin(-1)
    return 0.1 / f.shape[1] + 0.9 * score.softmax(1)


def patterns(t, start):
    rel = torch.arange(t)[:, None] - start[None]
    piece = (rel.clamp_min(0) // 2).clamp_max(2)
    return ((torch.arange(8) >> piece[..., None]) & 1).bool() & (rel[..., None] >= 0)


def logscore(x, m, R, par):
    # Conditional on a common noise draw, the target separates across tracks.
    # Both endpoints are visible. The final visibility is forced.
    st = ab.initial(x[0], par[0])
    dyn = ab.dynamics(par)
    score = 0.0
    for i in range(len(x)):
        if i:
            st = ab.predict(st, dyn)
            k = par[3] / st[6]
            ll = k * ((x[i, ..., 2] - st[5]).cos() - 1) - torch.special.i0e(k).log()
            score = score + m[i] * ll
            if i < len(x) - 1:
                prob = torch.where(m[i - 1], 0.92, 0.45).double()
                score = score + torch.where(m[i], prob, 1 - prob).log()
        st, ll = ab.observe(st, x[i], m[i], R)
        score = score + ll
    return score.sum(-1)


def conditional(x, m, R, par, flips):
    # Each batch row contains an eight-state orbit of one disjoint pair.
    u = torch.where(flips[:, :, :, None, None], x.flip(2)[:, :, None], x[:, :, None])
    v = torch.where(flips[:, :, :, None], m.flip(2)[:, :, None], m[:, :, None])
    return logscore(u, v, R[:, None, None], par).softmax(-1)


@torch.no_grad()
def step(y, v, h, par, rng, policy, net):
    b, t, k, n = h.shape
    a, raw, mask = aligned(y, v, h)
    R = ab.sample_noise(raw.transpose(0, 1), mask.transpose(0, 1), par, rng)
    perm = torch.rand((b * k, n), generator=rng).argsort(-1)
    x, m = pair_data(raw, mask, perm)
    f = features(x, m)
    start = torch.multinomial(weights(f, net, policy), 1, generator=rng).flatten() + 1
    flips = patterns(t, start)
    p = conditional(x, m, R.flatten().repeat_interleave(n // 2), par, flips)
    state = torch.multinomial(p, 1, generator=rng).flatten()
    do = (
        flips[:, torch.arange(len(state)), state]
        .T.reshape(b * k, n // 2, t)
        .transpose(1, 2)
    )
    ids = perm.view(b * k, 1, n // 2, 2)
    mapped = torch.where(do[..., None], ids.flip(-1), ids).flatten(2)
    lookup = mapped.gather(2, perm.argsort(-1)[:, None].expand(b * k, t, n))
    updated = lookup.gather(2, a).view(b, k, t, n).transpose(1, 2)
    # More than one boundary changes, e.g. a swap followed by a return.
    multi = flips[:, torch.arange(len(state)), state].diff(dim=0).sum(0) > 1
    return updated, dict(
        changed=float((state != 0).double().mean()),
        multi=float(multi.double().mean()),
        tail=float((state >= 4).double().mean()),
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
        rows.append((features(x, m), (switch[:-4] | switch[2:-2] | switch[4:]).T))
    return rows


def study(folder):
    assert torch.get_num_threads() == 1
    net, training = train([r for i in (10, 11, 12) for r in examples(folder, i)])
    print(training["positive"], training["windows"], flush=True)
    out = dict(training=training, rows=[])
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
    (OUT / "multi_time.json").write_text(json.dumps(out, indent=1, allow_nan=False))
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
            for k in ["changed", "multi", "tail"]:
                r[k] = float(
                    np.mean([s[k] for row in rows for s in row[tag]["rounds"]])
                )
        for metric in ["path", "end"]:
            d = np.array(
                [
                    np.mean(row["Learned"][metric]) - np.mean(row[tag][metric])
                    for row in rows
                ]
            )
            r[metric + "_learned_minus_ci"] = np.quantile(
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
        xticks=[0, 1], xticklabels=["Any", "Multiple cuts"], ylabel="Pairs changed (%)"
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
    fig.savefig(OUT / "multi_time.png", dpi=165)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
