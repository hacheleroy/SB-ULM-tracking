"""Simultaneous discrete flow on assignment cycles, with auxiliary-map MH."""

import json, sys, time, math, itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from . import discrete_flow as df
from .discrete_flow import (
    balance,
    score,
    targets,
    mt,
    OUT,
    lc,
    scenes,
    batch,
    counts,
    scores,
    tl,
    Bridge,
    OLD,
    REFIT,
    block,
)


def cycles(f):
    # The image of f^(2^k) is exactly the cyclic vertices for 2^k >= n.
    u = f
    for _ in range(math.ceil(math.log2(f.size(1)))):
        u = u.gather(1, u)
    active = torch.zeros_like(f, dtype=torch.bool).scatter_(1, u, True)
    p = torch.where(active, f, torch.arange(f.size(1)))
    return p, torch.where(active, p.argsort(1), f)


def midpoint(y, rng):
    # Reveal half of the target cycles in expectation, never half a cycle.
    r = torch.arange(y.size(1)).expand_as(y)
    for _ in range(y.size(1)):
        r = torch.minimum(r, r.gather(1, y))
    coin = torch.rand(y.shape, generator=rng) < 0.5
    return torch.where(coin.gather(1, r), y, torch.arange(y.size(1)))


def features(a, x, t, h):
    # Logits for column j requesting the row currently held by column k.
    z = a.gather(1, x[:, :, None].expand_as(a)).transpose(1, 2).clamp_min(-40)
    d = z.diagonal(dim1=1, dim2=2)
    gain = z + z.transpose(1, 2) - d[:, :, None] - d[:, None]
    same = torch.eye(z.size(1)).expand_as(z)
    f = torch.stack(
        [
            z / 6,
            gain.clamp(-30, 30) / 6,
            z.transpose(1, 2) / 6,
            d[:, :, None].expand_as(z) / 6,
            same,
            same * t,
            same * h,
        ],
        -1,
    )
    return z, f.float()


def logits(a, x, net, t, h):
    z, f = features(a, x, t, h)
    return (z + net(f).squeeze(-1).double()).log_softmax(-1)


def train(m):
    rng = torch.Generator().manual_seed(5100)
    torch.manual_seed(5101)
    y = torch.cat([targets(a, 48, rng) for a in m.split(4)]).flatten(0, 1)
    middle = midpoint(y, rng)
    start = torch.arange(16).expand_as(y)
    a = balance(m)
    net = nn.Sequential(nn.Linear(7, 12), nn.SiLU(), nn.Linear(12, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    schedule = [(start, y, 0, 1), (start, middle, 0, 0.5), (middle, y, 0.5, 0.5)]
    for j in range(600):
        x, end, t, h = schedule[j % 3]
        ix = torch.randint(len(y), (64,), generator=rng)
        q = logits(a[ix // 48], x[ix], net, t, h)
        teacher = x[ix].argsort(1).gather(1, end[ix])
        loss = -q.gather(2, teacher[..., None]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def logq(z, f):
    return z.gather(2, f[..., None]).sum((1, 2))


def ratio(m, a, x, z, f, net, t, h):
    p, back = cycles(f)
    y = x.gather(1, p)
    rev = logits(a, y, net, t, h)
    return y, score(m, y) - score(m, x) + logq(rev, back) - logq(z, f)


def step(m, a, x, net, rng, stages=1, correct=True):
    for j in range(stages):
        t, h = j / stages, 1 / stages
        z = logits(a, x, net, t, h)
        f = (z - torch.empty_like(z).exponential_(generator=rng).log()).argmax(2)
        if correct:
            y, d = ratio(m, a, x, z, f, net, t, h)
            take = torch.rand(len(x), generator=rng, dtype=z.dtype).log() < d
            x = torch.where(take[:, None], y, x)
        else:
            x = x.gather(1, cycles(f)[0])
    return x


def kernel(net, n):
    def draw(m, h, rng, w):
        ids = torch.arange(h.size(1)).expand_as(h)
        p = step(m, balance(m), ids, net, rng, n)
        return h.gather(1, p), int((p != ids).any(1).sum())

    return draw


TAGS = ["Block", "Serial", "Raw", "Parallel", "Two"]


def compare(m, p, net, serial, rule, seed):
    results = {}
    for tag in TAGS:
        rng = torch.Generator().manual_seed(seed)
        x = torch.arange(m.size(1)).expand(m.shape[:2])
        acc = torch.zeros_like(p)
        cpu = 0.0
        steps = 0
        rec = results[tag] = {}
        a = None
        while cpu < 0.4 or steps < 16:
            tick = time.process_time()
            prev = x
            if tag == "Block":
                x, _ = block(m.gather(1, x[:, :, None].expand_as(m)), x, rng, rule)
            else:
                if a is None:
                    a = balance(m)
                x = (
                    df.transition(m, x, rng, serial, True, a)
                    if tag == "Serial"
                    else step(m, a, x, net, rng, 2 if tag == "Two" else 1, tag != "Raw")
                )
            acc.scatter_add_(1, x[:, None], m.new_ones(len(x), 1, m.size(1)))
            cpu += time.process_time() - tick
            steps += 1
            if steps == 1:
                rec["changed"] = (x != prev).sum(1).tolist()
            if steps in [1, 16] or cpu <= 0.4:
                loss = float(mt.loss(acc / steps, p).mean())
                if steps in [1, 16]:
                    rec[str(steps)] = loss
                if cpu <= 0.4:
                    rec.update(timed=loss, steps=steps, cpu=cpu)
        assert "timed" in rec
    return results


def movie(folder, i, net, serial, rule):
    seed = 297301
    y, v, _, h, p = batch(folder, i, seed, torch.tensor(OLD, dtype=torch.double))
    pool = lc.phases(np.load(folder / f"iq{i}.npy"), 3)[0]
    _, _, truth = scenes(pool, seed + i)
    w = torch.tensor(REFIT, dtype=torch.double)
    h, _ = tl.sweep(
        y,
        v,
        h,
        p,
        torch.Generator().manual_seed(seed + 500 + i),
        False,
        w,
        step=Bridge(),
    )
    result = {}
    jobs = [
        ("Block", block, rule),
        ("Serial", df.kernel(serial), w),
        ("Parallel", kernel(net, 1), w),
        ("Two", kernel(net, 2), w),
    ]
    for j in np.roll(np.arange(len(jobs)), i):
        tag, fn, r = jobs[j]
        rng = torch.Generator().manual_seed(seed + 1000 + i)
        tick = time.process_time()
        new, _ = tl.sweep(y, v, h, p, rng, True, r, step=fn)
        pred = counts(new)
        duration = time.process_time() - tick
        result[tag] = dict(cpu=duration, **scores(pred, truth, v))
        print(i, tag, duration, np.mean(result[tag]["path"]), flush=True)
    return result


def run(folder):
    torch.set_num_threads(1)

    def data(i):
        path = folder / f"marginals{i}.pt"
        if not path.exists():
            torch.save(mt.data(folder, i), path)
        return torch.load(path, weights_only=True)[:2]

    net = train(torch.cat([data(i)[0] for i in [10, 11, 12]]))
    serial = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
    serial.load_state_dict(
        {
            k: torch.tensor(v)
            for k, v in json.loads((OUT / "discrete_flow.json").read_text())[
                "weights"
            ].items()
        }
    )
    serial.requires_grad_(False)
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    result = dict(
        weights={k: v.tolist() for k, v in net.state_dict().items()}, cuts={}, movies={}
    )
    for i in range(14, 20):
        m, p = data(i)
        result["cuts"][i] = [
            compare(m, p, net, serial, rule, 88300 + i * 10 + j) for j in range(3)
        ]
        print(i, [r["timed"] for r in result["cuts"][i][0].values()], flush=True)
    for i in range(14, 20):
        result["movies"][i] = movie(folder, i, net, serial, rule)
    (OUT / "parallel_flow.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    colors = ["#647480", "#9e6650", "#8c5582", "#007c71", "#315d95"]
    for a, key, title in zip(
        ax[:2], ["16", "timed"], ["A   16 updates", "B   400 ms per batch"]
    ):
        for j, k in enumerate(TAGS):
            val = [np.mean([s[k][key] for s in q]) for q in r["cuts"].values()]
            a.scatter(j + np.linspace(-0.11, 0.11, 6), val, color=colors[j])
            a.hlines(np.mean(val), j - 0.24, j + 0.24, color="#343e46")
        a.set(xticks=range(5), xticklabels=TAGS, ylabel="Squared marginal error")
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for k, c in zip(TAGS, colors):
        if k == "Raw":
            continue
        z = list(r["movies"].values())
        ax[2].scatter(
            np.mean([v[k]["cpu"] for v in z]),
            np.mean([v[k]["path"] for v in z]),
            s=54,
            color=c,
            label=k,
        )
    ax[2].set(xlabel="CPU seconds per batch", ylabel="Visible Brier score")
    ax[2].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=4,
        fontsize=8,
    )
    ax[2].set_title("C   One reverse sweep", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "parallel_flow.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
