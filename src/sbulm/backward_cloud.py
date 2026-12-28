"""Backward simulation over particle prefixes with marginalized oscillator states."""

import json, sys, time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from . import trajectory_smc as tr
from .trajectory_smc import ab, tl, block, K, OUT, SEED

TAGS = ["Trace", "Backward", "Adaptive", "Both"]


def overlap(left, right, par, terminal):
    # Rows are predicted prefixes, columns are specific sampled suffixes.
    # Integrate N_left N_right / N_stationary. Only right constants cancel.
    u, b, q, x, v, t, i = [h.unsqueeze(2) for h in ab.information(left)]
    r, c, f, y, w, l, j = [h.unsqueeze(1) for h in ab.information(right)]
    A, B, C = u + r - 1 / par[0], b + c, q + f - 1 / par[0]
    det = A * C - B.square()
    h, k = x + y, v + w
    lp = (
        0.5
        * (C * h.square().sum(-1) - 2 * B * (h * k).sum(-1) + A * k.square().sum(-1))
        / det
        - det.log()
    )
    lp += (u * q - b.square()).log() - 0.5 * (
        (left[0].unsqueeze(2) * x + left[1].unsqueeze(2) * v).sum(-1)
    )
    concentration = par[3] / (i + j)
    lp += concentration * ((t - l).cos() - 1) - torch.special.i0e(concentration).log()
    if not terminal:
        p = torch.where(i == 1, 0.92, 0.45).double()
        lp += torch.where(j == 0, p, 1 - p).log()
    return lp.sum(-1)


def cloud(y, v, par, net, seed, adaptive):
    rng = torch.Generator().manual_seed(seed)
    b, T, n = v.shape
    f = tr.future(y, v)
    rep = lambda z: z.repeat_interleave(K, 0)
    R = y.new_tensor(ab.NOISE)[torch.arange(b * K) % 3, None] ** 2
    z = rep(y[:, 0])
    state, l = ab.observe(ab.initial(z, par[0]), z, rep(v[:, 0]), R)
    w = l.sum(1).reshape(b, K)
    ids = torch.arange(K).expand(b, K)
    hist = [(None, None, None, ids, torch.arange(n).expand(b, K, n))]
    count = torch.zeros(b)
    for t in range(1, T):
        pred = ab.predict(state, ab.dynamics(par))
        weights = w.softmax(1)
        ne = 1 / weights.square().sum(1)
        a = ids
        for row in hist[-4:][::-1]:
            a = row[3].gather(1, a)
        distinct = torch.zeros_like(ids).scatter_(1, a, 1).sum(1)
        # Reduce pressure if recent resampling has already erased most lines.
        cut = torch.where(distinct < K / 4, K / 4, K / 2) if adaptive else K / 2
        do = ne < cut
        count += do
        anc = torch.where(do[:, None], tr.index(K, b, weights, rng), ids)
        flat = (anc + K * torch.arange(b)[:, None]).flatten()
        st = tuple(x[flat] for x in pred)
        noise = R[flat]
        obs, mask = rep(y[:, t]), rep(v[:, t])
        ll, x = tr.edges(st, obs, mask, rep(f[:, t]), noise, par, t == T - 1)
        z = tr.logits(ll, x, net).double()
        h = tr.permute(z, rng)
        inc = ll.gather(2, h[..., None]).sum((1, 2)) - tr.logq(z, h)
        hist.append(
            (
                tuple(x.unflatten(0, (b, K)) for x in pred),
                R.view(b, K),
                w,
                anc,
                h.view(b, K, n),
            )
        )
        w = torch.where(do[:, None], 0.0, w) + inc.reshape(b, K)
        state, _ = ab.observe(st, *ab.align(obs, mask, h), noise)
        R = noise
    return hist, w.softmax(1), R.view(b, K), count


def draw(y, v, par, bank, seed, backward):
    hist, p, R, count = bank
    b, T, n = v.shape
    rng = torch.Generator().manual_seed(seed)
    idx = tr.index(K, b, p, rng)
    noise = R.gather(1, idx)
    right = ab.initial(y[:, 0, None].expand(b, K, n, 3), par[0])
    result = []
    lines = []
    for t in range(T - 1, -1, -1):
        left, R0, w, parent, h = hist[t]
        lines.append(torch.zeros_like(idx).scatter_(1, idx, 1).sum(1))
        a = h.gather(1, idx[..., None].expand_as(h))
        result.append(a)
        if backward and t > 1:
            if t < T - 1:
                right = ab.predict(right, ab.dynamics(par, True))
            obs, ok = ab.align(
                y[:, t, None].expand(b, K, n, 3), v[:, t, None].expand(b, K, n), a
            )
            right, _ = ab.observe(right, obs, ok, noise[..., None])
            z = overlap(left, right, par, t == T - 1) + w[:, :, None]
            z.masked_fill_(R0[:, :, None] != noise[:, None], -torch.inf)
            idx = (z - torch.empty_like(z).exponential_(generator=rng).log()).argmax(1)
        else:
            idx = parent.gather(1, idx)
    return torch.stack(result[::-1], 1), torch.stack(lines[::-1], 1)


def exact(par, net, prior):
    # Reuse the archived two-bubble experiment and its fully enumerated law.
    t = torch.arange(8, dtype=torch.double) - 3.5
    x = torch.stack([0.057 * t, 0.02 * t.sin(), 0.08 * t.cos()], 1)
    y = torch.stack([x, -x], 1)[None].repeat(256, 1, 1, 1)
    v = torch.ones(y.shape[:-1], dtype=torch.bool)
    out = {}
    p = y.new_tensor(prior)
    for j in (0, 1):
        bank = cloud(y, v, par, net, SEED + 733, j)
        for k in (0, 1):
            h, _ = draw(y, v, par, bank, 947, k)
            ix = (h[:, 1:, :, 0] * (2 ** torch.arange(7))[:, None]).sum(1)
            q = y.new_zeros(256, 128).scatter_add_(
                1, ix, torch.full_like(ix, 1 / K, dtype=y.dtype)
            )
            out[TAGS[2 * j + k]] = dict(
                tv=float((q - p).abs().sum(1).mean() / 2),
                covered=float(((q > 0) * p).sum(1).mean()),
                effective=float((1 / q.square().sum(1)).mean()),
            )
    return out


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    par = json.loads((root / "motion_fit.json").read_text())
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    ref = json.loads((OUT / "trajectory_smc.json").read_text())
    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    net.load_state_dict({k: torch.tensor(x) for k, x in ref["weights"].items()})
    out = dict(exact=exact(par, net, ref["crossing"]["exact"]), rows=[])
    print(out["exact"], flush=True)
    for i in range(14, 20):
        y, v, truth = tr.data(root, i, 6)
        row = dict(source=i)
        for j in (0, 1):
            tick = time.process_time()
            bank = cloud(y, v, par, net, SEED + 500 + i, j)
            cpu = time.process_time() - tick
            for k in (0, 1):
                tag = TAGS[2 * j + k]
                tick = time.process_time()
                h, l = draw(y, v, par, bank, SEED + 900 + i, k)
                elapsed = cpu + time.process_time() - tick
                w = torch.full_like(bank[1], 1 / K)
                item = row[tag] = dict(
                    resamples=bank[-1].tolist(),
                    lines=l[:, [31, 63, 95, 127]].tolist(),
                    cpu=elapsed,
                    raw=tr.stats(h, w, truth, v),
                )
                rng = torch.Generator().manual_seed(SEED + 900 + i)
                tr.index(
                    K, len(y), bank[1], rng
                )  # Match the previous post-resampling stream.
                tick = time.process_time()
                z, _ = tl.sweep(y, v, h, par, rng, True, rule, step=block)
                item["total"] = elapsed + time.process_time() - tick
                item["move"] = tr.stats(z, w, truth, v)
                print(i, tag, np.mean(item["move"]["path"]), flush=True)
        out["rows"].append(row)
    (OUT / "backward_cloud.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(TAGS, ["#777f93", "#175d97", "#b46326", "#007961"])
    ):
        rows = [r[tag] for r in out["rows"]]
        for a, val in zip(
            ax[:2], [[x["lines"] for x in rows], [x["raw"]["modes"] for x in rows]]
        ):
            a.plot(
                [32, 64, 96, 128],
                np.mean(val, (0, 1)),
                marker="o",
                color=c,
                label=tag,
                ls="--" if j >= 2 else "-",
            )
            a.set(xticks=[32, 64, 96, 128], xlabel="Frame")
        for r in rows:
            ax[2].plot(
                [0, 1],
                [np.mean(r[k]["path"]) for k in ["raw", "move"]],
                color=c,
                alpha=0.16,
            )
        ax[2].plot(
            [0, 1],
            [np.mean([r[k]["path"] for r in rows]) for k in ["raw", "move"]],
            color=c,
            marker="o",
        )
    ax[2].set(xticks=[0, 1], xticklabels=["Before sweep", "After sweep"])
    for a, title in zip(
        ax,
        [
            "Distinct particle indices",
            "Effective visible assignments",
            "Identity Brier score",
        ],
    ):
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(OUT / "backward_cloud.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
