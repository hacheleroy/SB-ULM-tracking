"""Global autoregressive association bridge with exact incremental path weights."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .movie_mh import block, tl, ab, lc, scenes, scores, OUT

K = 24
SEED = 435500
TAGS = ["Filter", "Bridge", "SMC", "RawSweep", "Move"]


def future(y, v):
    # Backward soft links propagate velocity evidence through the whole suffix.
    out = torch.zeros_like(y)
    for t in range(y.size(1) - 2, -1, -1):
        d = y[:, t + 1, None, :, :] - y[:, t, :, None, :]
        w = -d[..., :2].square().sum(-1) / 0.11 + 3 * (d[..., 2].cos() - 1)
        w = w.masked_fill(~v[:, t + 1, None], -1e5)
        p = w.softmax(-1) * v[:, t + 1, None].any(-1, keepdim=True)
        out[:, t, :, :2] = (
            (0.5 * d[..., :2] + 0.5 * out[:, t + 1, None, :, :2]) * p[..., None]
        ).sum(2)
        out[:, t, :, 2] = p.amax(-1)
        out[:, t] *= v[:, t, :, None]
    return out


def edges(st, y, v, f, R, par, terminal):
    x, u, p, _, _, angle, age = st
    S = p + R
    delta = y[:, :, None, :2] - x[:, None]
    d = 0.5 * delta.square().sum(-1) / S[:, None]
    k = par[3] / age
    phase = (
        k[:, None] * ((y[:, :, None, 2] - angle[:, None]).cos() - 1)
        - torch.special.i0e(k).log()[:, None]
    )
    prob = torch.where(age == 1, 0.92, 0.45).double()
    ll = torch.where(v[:, :, None], phase - d - S.log()[:, None], 0.0)
    if not terminal:
        ll = ll + torch.where(v[:, :, None], prob[:, None], 1 - prob[:, None]).log()
    # Velocity implied by the next prediction of the latent oscillator.
    c, s = ab.dynamics(par)[:2]
    vel = (c - 1) * x + s * u
    vel_err = f[:, :, None, :2] - vel[:, None]
    expand = lambda x: x.expand_as(d)
    feat = torch.stack(
        [
            d.log1p(),
            phase / 5,
            expand(S.log()[:, None]),
            expand(age.log()[:, None]),
            expand(v[:, :, None].double()),
            vel_err.square().sum(-1) / 0.04,
            (vel_err * delta).sum(-1) / 0.04,
            expand(f[:, :, 2, None]),
        ],
        -1,
    )
    return ll, (feat * v[:, :, None, None]).float().clamp(-8, 8)


def logits(ll, f, net):
    z = ll.clamp_min(-55).float()
    if net is not None:
        z = z + net(f).squeeze(-1)
    for _ in range(4):
        z = z.log_softmax(2).log_softmax(1)
    return z.clamp_min(-50)


def permute(z, rng):
    # Query detections in observed order. Missing slots are included in both laws.
    used = torch.zeros_like(z[:, 0], dtype=torch.bool)
    g = -torch.empty_like(z, dtype=torch.double).exponential_(generator=rng).log()
    a = []
    for j in range(z.size(1)):
        i = (z[:, j] + g[:, j]).masked_fill(used, -torch.inf).argmax(1)
        a.append(i)
        used.scatter_(1, i[:, None], True)
    return torch.stack(a, 1)


def logq(z, h):
    # Columns in sampled order. At row j, the first j choices are unavailable.
    ordered = z.gather(2, h[:, None].expand_as(z))
    return (
        ordered.diagonal(dim1=1, dim2=2)
        - ordered.masked_fill(
            torch.ones_like(ordered, dtype=torch.bool).tril(-1), -torch.inf
        ).logsumexp(2)
    ).sum(1)


def examples(y, v, truth, par):
    f = future(y, v)
    R = y.new_tensor(ab.NOISE)[torch.arange(len(y)) % 3, None] ** 2
    state, _ = ab.observe(ab.initial(y[:, 0], par[0]), y[:, 0], v[:, 0], R)
    rows = []
    for t in range(1, len(y[0])):
        state = ab.predict(state, ab.dynamics(par))
        ll, x = edges(state, y[:, t], v[:, t], f[:, t], R, par, t == y.size(1) - 1)
        rows.append((ll, x, truth[:, t]))
        state, _ = ab.observe(state, *ab.align(y[:, t], v[:, t], truth[:, t]), R)
    return rows


def train(rows):
    ll, x, h = map(torch.cat, zip(*rows))
    torch.manual_seed(917)
    net = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    curve = []
    for epoch in range(9):
        losses = []
        for i in torch.randperm(len(x)).split(96):
            loss = -logq(logits(ll[i], x[i], net), h[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
    return net.requires_grad_(False), curve


def index(k, b, prob, rng):
    # Systematic resampling independently for each scene.
    u = (torch.rand((b, 1), generator=rng, dtype=prob.dtype) + torch.arange(k)) / k
    return torch.searchsorted(prob.cumsum(1), u).clamp_max(k - 1)


def resample_path(h, w, rng):
    b, t, k, n = h.shape
    return h.gather(2, index(k, b, w, rng)[:, None, :, None].expand(b, t, k, n))


def generate(y, v, par, net, seed, correct=True, k=K):
    assert k % 3 == 0
    rng = torch.Generator().manual_seed(seed)
    b, T, n = v.shape
    f = future(y, v) if net is not None else torch.zeros_like(y)
    rep = lambda z: z.repeat_interleave(k, 0)
    R = y.new_tensor(ab.NOISE)[torch.arange(b * k) % 3, None] ** 2
    z = rep(y[:, 0])
    state, l = ab.observe(ab.initial(z, par[0]), z, rep(v[:, 0]), R)
    w = l.sum(1).reshape(b, k) if correct else y.new_zeros((b, k))
    path = torch.empty((b, k, T, n), dtype=torch.long)
    path[:, :, 0] = torch.arange(n)
    ess = []
    for t in range(1, T):
        weights = w.softmax(1)
        ne = 1 / weights.square().sum(1)
        if correct:
            do = ne < k / 2
            anc = torch.where(do[:, None], index(k, b, weights, rng), torch.arange(k))
            flat = (anc + k * torch.arange(b)[:, None]).flatten()
            state = tuple(x[flat] for x in state)
            R = R[flat]
            path[:, :, :t] = (
                path[:, :, :t].reshape(b * k, t, n)[flat].reshape(b, k, t, n)
            )
            w = torch.where(do[:, None], 0.0, w)
        obs, mask = rep(y[:, t]), rep(v[:, t])
        state = ab.predict(state, ab.dynamics(par))
        ll, x = edges(state, obs, mask, rep(f[:, t]), R, par, t == T - 1)
        z = logits(ll, x, net).double()
        h = permute(z, rng)
        if correct:
            inc = ll.gather(2, h[..., None]).sum((1, 2)) - logq(z, h)
            w = w + inc.reshape(b, k)
        path[:, :, t] = h.reshape(b, k, n)
        state, _ = ab.observe(state, *ab.align(obs, mask, h), R)
        ess.append(1 / w.softmax(1).square().sum(1))
    return path.transpose(1, 2), w.softmax(1), float(torch.stack(ess).mean())


def stats(h, w, truth, v):
    b, t, k, n = h.shape
    p = w.new_zeros(b, t, n, n)
    p.scatter_add_(3, h.transpose(2, 3), w[:, None, None].expand(b, t, n, k))
    # Inverse collision probability of complete visible assignments at each checkpoint.
    modes = []
    for j in (31, 63, 95, 127):
        s = h[:, j].masked_fill(~v[:, j, None], -1)
        same = (s[:, :, None] == s[:, None, :]).all(-1)
        modes.append(1 / (w[:, :, None] * w[:, None, :] * same).sum((1, 2)))
    disagree = ((1 - p.square().sum(3)) * v).sum((1, 2)) / v.sum((1, 2))
    return dict(
        **scores(p, truth, v),
        modes=torch.stack(modes, 1).tolist(),
        disagreement=disagree.tolist(),
    )


def data(root, i, b):
    pool = lc.phases(np.load(root / f"iq{i}.npy"), 3)[0]
    y, v, h = scenes(pool, SEED + i, b=b)
    return y.double(), v, h


def crossing(par, net, repeats=256):
    # All 2^7 identity histories and all three localization noise hypotheses.
    from .multi_time import logscore

    t = torch.arange(8, dtype=torch.double) - 3.5
    x = torch.stack([0.057 * t, 0.02 * t.sin(), 0.08 * t.cos()], 1)
    y = torch.stack([x, -x], 1)[None]
    v = torch.ones((1, 8, 2), dtype=torch.bool)
    bits = 2 ** torch.arange(7)
    a = torch.arange(128)[:, None].bitwise_and(bits).ne(0).long()
    b = torch.nn.functional.pad(a, (1, 0))
    h = torch.stack([b, 1 - b], -1)
    z, m = ab.align(y.expand(128, -1, -1, -1), v.expand(128, -1, -1), h)
    ll = torch.stack(
        [
            logscore(
                z.transpose(0, 1), m.transpose(0, 1), y.new_full((128, 1), sd**2), par
            )
            for sd in ab.NOISE
        ]
    )
    p = ll.logsumexp(0).softmax(0)
    out = dict(exact=p.tolist(), effective=1 / p.square().sum().item())
    for tag in TAGS[:3]:
        path, w, _ = generate(
            y.repeat(repeats, 1, 1, 1),
            v.repeat(repeats, 1, 1),
            par,
            None if tag == "Filter" else net,
            SEED + 733,
            tag != "Bridge",
        )
        idx = (path[:, 1:, :, 0] * bits[:, None]).sum(1)
        q = y.new_zeros(repeats, 128).scatter_add_(1, idx, w)
        out[tag] = dict(
            tv=float((q - p).abs().sum(1).mean() / 2),
            covered=float(((q > 0) * p).sum(1).mean()),
            effective=float((1 / q.square().sum(1)).mean()),
            pooled_tv=float((q.mean(0) - p).abs().sum() / 2),
        )
    return out


def run(root):
    torch.set_num_threads(1)
    par = json.loads((root / "motion_fit.json").read_text())
    rule = json.loads((OUT / "block_risk.json").read_text())["training"]["rule"]
    net, curve = train(
        [row for i in (10, 11, 12) for row in examples(*data(root, i, 12), par)]
    )
    out = dict(
        weights={k: v.tolist() for k, v in net.state_dict().items()},
        curve=curve,
        crossing=crossing(par, net),
        rows=[],
    )
    print(curve, flush=True)
    for i in range(14, 20):
        y, v, truth = data(root, i, 6)
        row = dict(source=i)
        for tag in TAGS[:3]:
            tick = time.process_time()
            h, w, ess = generate(
                y,
                v,
                par,
                None if tag == "Filter" else net,
                SEED + 500 + i,
                tag != "Bridge",
            )
            cpu = time.process_time() - tick
            row[tag] = dict(cpu=cpu, ess=ess, **stats(h, w, truth, v))
            if tag != "Filter":
                tick = time.process_time()
                rng = torch.Generator().manual_seed(SEED + 900 + i)
                z = resample_path(h, w, rng)
                z, _ = tl.sweep(y, v, z, par, rng, True, rule, step=block)
                row["Move" if tag == "SMC" else "RawSweep"] = dict(
                    cpu=cpu + time.process_time() - tick,
                    **stats(z, torch.full_like(w, 1 / K), truth, v),
                )
        out["rows"].append(row)
        print(i, [np.mean(row[k]["path"]) for k in TAGS], flush=True)
    (OUT / "trajectory_smc.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for tag, c in zip(TAGS, ["#a86b32", "#697888", "#953e67", "#315e98", "#00796a"]):
        r = [v[tag] for v in out["rows"]]
        ax[0].plot(
            range(1, 5),
            [np.mean([s[k] for s in r]) for k in ["early", "middle", "late", "last"]],
            marker="o",
            ms=4,
            color=c,
            label=tag,
        )
        ax[1].plot(
            range(1, 5),
            np.mean([s["modes"] for s in r], (0, 1)),
            marker="o",
            ms=4,
            color=c,
        )
        ax[2].scatter(
            np.mean([s["disagreement"] for s in r]),
            np.mean([s["path"] for s in r]),
            color=c,
            s=52,
        )
    for a in ax[:2]:
        a.set(xticks=range(1, 5), xlabel="Sequence quarter")
    ax[0].set_ylabel("Visible Brier score")
    ax[1].set_ylabel("Effective visible permutations")
    ax[2].set(xlabel="Weighted identity disagreement", ylabel="Visible Brier score")
    for a, title in zip(
        ax, ["A   Identity error", "B   Checkpoint diversity", "C   Full sequences"]
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "trajectory_smc.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
