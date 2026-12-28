"""Learn a backward MH kernel for alternative identities on a frozen SMC cloud."""

import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from .backward_cloud import cloud, overlap, tr, ab, tl, block, OUT, SEED, K

TAGS = ["Direct", "Proposal", "MH"]
BUDGET = 6.0


def distances(h, v):
    return ((h[:, :, None] != h[:, None]) & v[:, None, None]).sum(-1).double()


def logits(z, d, theta):
    # Positive inverse temperature, a bonus for changing support and a distance term.
    valid = torch.isfinite(z)
    a = (
        z.masked_fill(~valid, 0.0) * theta[0].exp()
        + theta[1] * (d > 0)
        + theta[2] * d.log1p()
    )
    return a.masked_fill(~valid, -torch.inf)


def flux(z, d, theta):
    p = z.softmax(-1)
    q = logits(z[:, None], d, theta).softmax(-1)
    flow = p[:, :, None] * q
    return torch.minimum(flow, flow.transpose(1, 2))


def fit(rows):
    z, d = map(torch.cat, zip(*rows))
    torch.manual_seed(519)
    theta = torch.zeros(3, dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.045)
    curve = []
    for epoch in range(10):
        value = []
        for i in torch.randperm(len(z)).split(256):
            f = flux(z[i], d[i], theta)
            jump = (f * d[i]).sum((1, 2)).mean()
            loss = -jump + 0.001 * theta.square().sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            value.append(jump.item())
        curve.append(float(np.mean(value)))
    assert torch.isfinite(theta).all()
    return theta.detach(), curve


def transition(z, d, old, theta, rng, correct):
    # One row per suffix, one column per possible prefix.
    b, k = old.shape
    row = torch.arange(b)[:, None]

    def law(i):
        return logits(z, d[row, i], theta).log_softmax(-1)

    q = law(old)
    new = (q - torch.empty_like(q).exponential_(generator=rng).log()).argmax(-1)
    if not correct:
        return new
    at = lambda a, i: a.gather(2, i[..., None]).squeeze(-1)
    ratio = at(z, new) - at(z, old) + at(law(new), old) - at(q, new)
    accept = torch.rand(old.shape, generator=rng, dtype=z.dtype).log() < ratio
    return torch.where(accept, new, old)


def draw(y, v, par, bank, seed, tag, theta, collect=None):
    hist, p, R, _ = bank
    b, T, n = v.shape
    rng = torch.Generator().manual_seed(seed)
    idx = tr.index(K, b, p, rng)
    noise = R.gather(1, idx)
    right = ab.initial(y[:, 0, None].expand(b, K, n, 3), par[0])
    result = []
    jumps = []
    for t in range(T - 1, -1, -1):
        left, R0, w, parent, h = hist[t]
        a = h.gather(1, idx[..., None].expand_as(h))
        result.append(a)
        if t <= 1:
            continue
        if t < T - 1:
            right = ab.predict(right, ab.dynamics(par, True))
        obs, ok = ab.align(
            y[:, t, None].expand(b, K, n, 3), v[:, t, None].expand(b, K, n), a
        )
        right, _ = ab.observe(right, obs, ok, noise[..., None])
        z = overlap(left, right, par, t == T - 1) + w[:, :, None]
        z.masked_fill_(R0[:, :, None] != noise[:, None], -torch.inf)
        old = parent.gather(1, idx)
        d = distances(hist[t - 1][-1], v[:, t - 1])
        if collect is not None:
            collect.append(
                (z[:, :, :4].transpose(1, 2).reshape(-1, K), d.repeat_interleave(4, 0))
            )
        if tag == "Direct":
            idx = (z - torch.empty_like(z).exponential_(generator=rng).log()).argmax(1)
        else:
            idx = transition(z.transpose(1, 2), d, old, theta, rng, tag == "MH")
        jumps.append(d[torch.arange(b)[:, None], old, idx].mean())
    return torch.stack(result[::-1], 1), float(torch.stack(jumps).mean())


def exact(par, net, theta, prior):
    t = torch.arange(8, dtype=torch.double) - 3.5
    x = torch.stack([0.057 * t, 0.02 * t.sin(), 0.08 * t.cos()], 1)
    y = torch.stack([x, -x], 1)[None].repeat(256, 1, 1, 1)
    v = torch.ones(y.shape[:-1], dtype=torch.bool)
    bank = cloud(y, v, par, net, SEED + 733, False)
    p = y.new_tensor(prior)
    out = {}
    for tag in TAGS:
        h, jump = draw(y, v, par, bank, 947, tag, theta)
        ix = (h[:, 1:, :, 0] * (2 ** torch.arange(7))[:, None]).sum(1)
        q = y.new_zeros(256, 128).scatter_add_(
            1, ix, torch.full_like(ix, 1 / K, dtype=y.dtype)
        )
        out[tag] = dict(
            tv=float((q - p).abs().sum(1).mean() / 2),
            covered=float(((q > 0) * p).sum(1).mean()),
            jump=jump,
        )
    return out


def trial(y, v, truth, par, bank, i, tag, theta, rule):
    # Only complete checkpoints available by the common CPU deadline count.
    start = time.process_time()
    z, jump = draw(y, v, par, bank, SEED + 900 + i, tag, theta)
    rng = torch.Generator().manual_seed(SEED + 900 + i)
    tr.index(K, len(y), bank[1], rng)
    snapshots = [(time.process_time() - start, z)]
    while snapshots[-1][0] <= BUDGET or len(snapshots) < 2:
        z, _ = tl.sweep(y, v, z, par, rng, True, rule, step=block)
        snapshots.append((time.process_time() - start, z))
    eligible = [j for j, (s, _) in enumerate(snapshots) if s <= BUDGET]
    if not eligible:
        raise RuntimeError("CPU budget shorter than backward pass")
    w = torch.full_like(bank[1], 1 / K)
    return dict(
        jump=jump,
        times=[s for s, _ in snapshots],
        sweeps=eligible[-1],
        **{
            name: tr.stats(snapshots[j][1], w, truth, v)
            for name, j in zip(["raw", "one", "timed"], [0, 1, eligible[-1]])
        },
    )


def run(root):
    torch.set_num_threads(1)
    par = json.loads((root / "motion_fit.json").read_text())
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    ref = json.loads((OUT / "trajectory_smc.json").read_text())
    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    net.load_state_dict({k: torch.tensor(x) for k, x in ref["weights"].items()})
    net.requires_grad_(False)
    rows = []
    for i in (10, 11, 12):
        y, v, _ = tr.data(root, i, 6)
        bank = cloud(y, v, par, net, SEED + 500 + i, False)
        draw(y, v, par, bank, SEED + 900 + i, "Direct", None, rows)
    theta, curve = fit(rows)
    out = dict(
        theta=theta.tolist(),
        curve=curve,
        budget=BUDGET,
        rows=[],
        exact=exact(par, net, theta, ref["crossing"]["exact"]),
    )
    print(theta, curve, out["exact"], flush=True)
    for i in range(14, 20):
        y, v, truth = tr.data(root, i, 6)
        start = time.process_time()
        bank = cloud(y, v, par, net, SEED + 500 + i, False)
        row = dict(source=i, filter=time.process_time() - start)
        for tag in np.roll(TAGS, i % 3):
            r = row[str(tag)] = trial(y, v, truth, par, bank, i, str(tag), theta, rule)
            print(
                i, tag, r["times"], r["sweeps"], np.mean(r["timed"]["path"]), flush=True
            )
        out["rows"].append(row)
    (OUT / "learned_backward.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(zip(TAGS, ["#3a60a5", "#be6d32", "#007869"])):
        rows = [r[tag] for r in out["rows"]]
        for a, val in zip(
            ax,
            [
                [r["jump"] for r in rows],
                [np.mean(r["one"]["path"]) for r in rows],
                [np.mean(r["timed"]["path"]) for r in rows],
            ],
        ):
            a.scatter(np.full(len(val), j), val, s=23, alpha=0.52, color=c)
            a.scatter(j, np.mean(val), s=380, marker="_", linewidths=3, color=c)
    for a, title in zip(
        ax,
        [
            "Changed labels per boundary",
            "Brier after one sweep",
            f"Brier at {BUDGET:g} CPU s",
        ],
    ):
        a.set(xticks=range(3), xticklabels=TAGS, xlim=(-0.5, 2.5))
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "learned_backward.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
