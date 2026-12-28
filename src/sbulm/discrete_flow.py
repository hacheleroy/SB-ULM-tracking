"""Discrete flow matching on permutations by random-order reveal and repair."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from . import marginal_time as mt
from .movie_mh import (
    block,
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
)


def targets(m, num, rng):
    # Reverse sampling from the log-permanent recurrence.
    B, n, _ = m.shape
    L = m.new_zeros(B, 1)
    layers = []
    for col, (src, j) in enumerate(mt.layers(n)):
        z = L[:, src] + m[:, :, col][:, j]
        L = z.logsumexp(2)
        layers.append((src, j, (z - L[:, :, None]).exp()))
    idx = torch.zeros((B, num), dtype=torch.long)
    out = []
    for src, j, pr in layers[::-1]:
        p = pr[torch.arange(B)[:, None], idx]
        a = torch.multinomial(p.flatten(0, 1), 1, generator=rng).view(B, num)
        out.append(j[idx, a])
        idx = src[idx, a]
    return torch.stack(out[::-1], 2)


def balance(m):
    a = m
    for _ in range(6):
        a = a.log_softmax(2).log_softmax(1)
    return a


def path(a, start, order, net=None, rng=None, end=None, teacher=False):
    # Reveal one destination column per tick. Swap the chosen row into
    # that slot, so the state stays a permutation even before the last tick.
    b, n = start.shape
    i = torch.arange(b)
    rows = torch.arange(n)[None]
    x = start.clone()
    logq = a.new_zeros(b)
    available = torch.ones_like(x, dtype=torch.bool)
    examples = []
    for tick in range(n - 1):
        col = order[:, tick]
        old = x[i, col]
        current = a[i, :, col].clamp_min(-35.0)
        if net is not None or teacher:
            other = x.argsort(1)
            alt = a[i[:, None], old[:, None], other]
            gain = current + alt - a[i, old, col][:, None] - a[i[:, None], rows, other]
            f = torch.stack(
                [
                    current / 5,
                    gain.clamp(-30, 30) / 5,
                    alt.clamp_min(-30) / 5,
                    (rows == old[:, None]).double(),
                    current * 0 + tick / n,
                ],
                2,
            ).float()
            if teacher:
                examples.append((f, current, available.clone(), end[i, col]))
            else:
                current = current + net(f).squeeze(-1).double()
        z = current.masked_fill(~available, -torch.inf).log_softmax(1)
        if end is None:
            row = (z - torch.empty_like(z).exponential_(generator=rng).log()).argmax(1)
        else:
            row = end[i, col]
        logq += z[i, row]
        loc = (x == row[:, None]).long().argmax(1)
        x[i, loc] = old
        x[i, col] = row
        available[i, row] = False
    if teacher:
        return [torch.cat(s) for s in zip(*examples)]
    return x, logq


def train(m):
    rng = torch.Generator().manual_seed(971)
    torch.manual_seed(445)
    data = []
    for a in m.split(4):
        dst = targets(a, 48, rng).flatten(0, 1)
        src = torch.arange(a.size(1)).expand_as(dst)
        order = torch.rand(src.shape, generator=rng).argsort(1)
        data.append(
            path(balance(a).repeat_interleave(48, 0), src, order, end=dst, teacher=True)
        )
    f, b, mask, label = [torch.cat(s) for s in zip(*data)]
    net = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.015)
    for it in range(500):
        idx = torch.randint(len(f), (512,), generator=rng)
        z = b[idx] + net(f[idx]).squeeze(-1)
        loss = nn.functional.cross_entropy(
            z.masked_fill(~mask[idx], -torch.inf), label[idx]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.requires_grad_(False)


def score(m, x):
    return m.gather(1, x[:, None]).sum((1, 2))


def transition(m, x, rng, net, correct=True, a=None):
    if a is None:
        a = balance(m)
    order = torch.rand(x.shape, generator=rng).argsort(1)
    y, q = path(a, x, order, net, rng)
    if not correct:
        return y
    _, back = path(a, y, order, net, end=x)
    delta = score(m, y) - score(m, x) + back - q
    take = torch.rand(len(x), generator=rng, dtype=m.dtype).log() < delta
    return torch.where(take[:, None], y, x)


def kernel(net):
    def draw(m, h, rng, w):
        ids = torch.arange(h.size(1)).expand_as(h)
        move = transition(m, ids, rng, net)
        return h.gather(1, move), int((move != ids).any(1).sum())

    return draw


def compare(m, p, net, rule, seed):
    # Compare one and 16 updates, then run to a CPU ceiling.
    results = {}
    for tag in ["Block", "Balanced", "Raw", "Flow"]:
        rng = torch.Generator().manual_seed(seed)
        x = torch.arange(m.size(1)).expand(m.shape[:2])
        acc = torch.zeros_like(p)
        cpu = 0
        steps = 0
        rec = results[tag] = {}
        a = None
        while cpu < 0.4 or steps < 16:
            tick = time.process_time()
            if tag == "Block":
                x, _ = block(m.gather(1, x[:, :, None].expand_as(m)), x, rng, rule)
            else:
                if a is None:
                    a = balance(m)
                x = transition(
                    m, x, rng, None if tag == "Balanced" else net, tag != "Raw", a
                )
            acc.scatter_add_(1, x[:, None], m.new_ones(len(x), 1, m.size(1)))
            cpu += time.process_time() - tick
            steps += 1
            if steps in [1, 16] or cpu <= 0.4:
                loss = float(mt.loss(acc / steps, p).mean())
                if steps in [1, 16]:
                    rec[str(steps)] = loss
                if cpu <= 0.4:
                    rec.update(timed=loss, steps=steps, cpu=cpu)
        assert "timed" in rec
    return results


def movie(folder, i, net, rule, only_block=False):
    seed = 277101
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
    for tag, step, r in [
        ("Block", block, rule),
        ("Balanced", kernel(None), w),
        ("Flow", kernel(net), w),
    ]:
        if only_block and tag != "Block":
            continue
        rng = torch.Generator().manual_seed(seed + 1000 + i)
        t = time.process_time()
        new, _ = tl.sweep(y, v, h, p, rng, True, r, step=step)
        pred = counts(new)
        duration = time.process_time() - t
        result[tag] = dict(cpu=duration, **scores(pred, truth, v))
        print(i, tag, duration, np.mean(result[tag]["path"]), flush=True)
        if tag == "Block":
            # Additional work-matched control after the one-sweep comparison.
            t = time.process_time()
            again, _ = tl.sweep(y, v, new, p, rng, False, r, step=step)
            avg = 0.5 * (pred + counts(again))
            result["Twice"] = dict(
                cpu=duration + time.process_time() - t, **scores(avg, truth, v)
            )
    return result


def run(folder):
    torch.set_num_threads(1)

    def data(i):
        path = folder / f"marginals{i}.pt"
        if not path.exists():
            torch.save(mt.data(folder, i), path)
        return torch.load(path, weights_only=True)[:2]

    net = train(torch.cat([data(i)[0] for i in [10, 11, 12]]))
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    result = dict(
        weights={k: v.tolist() for k, v in net.state_dict().items()}, cuts={}, movies={}
    )
    for i in range(14, 20):
        m, p = data(i)
        result["cuts"][i] = [
            compare(m, p, net, rule, 76100 + i * 10 + j) for j in range(3)
        ]
        print(i, result["cuts"][i][0], flush=True)
    for i in range(14, 20):
        result["movies"][i] = movie(folder, i, net, rule)
    (OUT / "discrete_flow.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, key, title in zip(
        ax[:2], ["16", "timed"], ["A   16 updates", "B   400 ms per batch"]
    ):
        for j, k in enumerate(["Block", "Balanced", "Raw", "Flow"]):
            val = [np.mean([s[k][key] for s in q]) for q in r["cuts"].values()]
            a.scatter(
                j + np.linspace(-0.11, 0.11, 6),
                val,
                color=["#647480", "#9e6650", "#8c5582", "#007c71"][j],
            )
            a.hlines(np.mean(val), j - 0.24, j + 0.24, color="#343e46")
        a.set(
            xticks=range(4),
            xticklabels=["Block", "Balanced", "Raw", "Flow"],
            ylabel="Squared marginal error",
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for k, c in zip(
        ["Block", "Balanced", "Flow", "Twice"],
        ["#647480", "#9e6650", "#007c71", "#8c5582"],
    ):
        z = list(r["movies"].values())
        ax[2].scatter(
            np.mean([v[k]["cpu"] for v in z]),
            np.mean([v[k]["path"] for v in z]),
            s=54,
            color=c,
            label=k,
        )
    ax[2].set(xlabel="CPU seconds per batch", ylabel="Visible Brier score")
    ax[2].legend(frameon=False, loc="upper right", fontsize=8)
    ax[2].set_title("C   Full trajectories", loc="left", weight="bold", fontsize=11)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "discrete_flow.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
