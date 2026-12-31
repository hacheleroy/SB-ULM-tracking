"""Generate complete tracks around pivots using a learned velocity mixture."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
import torch
from .latent_revisions import T, H, scenes, endpoints, OUT
from .gap_transfer import acquire
from .residual_bridge import TEST


def velocities():
    angle = np.arange(16) * np.pi / 8
    unit = np.c_[np.cos(angle), np.sin(angle)]
    return np.vstack([np.zeros(2), 0.75 * unit, 1.15 * unit])


def candidates(obs, piv):
    # No latent labels enter this function. Each velocity proposes a moving
    # tube, with a categorical spatial distribution in every sampled frame.
    t, xy, iq = obs
    slots = np.full((T, 12), -1)
    off = np.searchsorted(t, t)
    slots[t, np.arange(len(t)) - off] = np.arange(len(t))
    dt = np.arange(T)[None, :] - t[piv, None]
    pred = (
        xy[piv, None, None, :] + velocities()[None, :, None, :] * dt[:, None, :, None]
    )
    target = xy[slots]
    d2 = sum((pred[..., j, None] - target[None, None, :, :, j]) ** 2 for j in range(2))
    d2 = np.where(slots[None, None] < 0, 1.0e5, d2)
    nearest = d2.argmin(-1)
    index = slots[np.arange(T), nearest]
    delta = np.sqrt(d2.min(-1))
    scale = 0.61 + 0.06 * abs(dt[:, None, :, None])
    density = np.exp(-d2 / (2 * scale**2)) * (slots[None, None] >= 0)
    density /= np.maximum(density.sum(-1, keepdims=True), 1e-30)
    # Small contamination gives positive mass to every available detection.
    uniform = (slots >= 0) / np.maximum((slots >= 0).sum(-1, keepdims=True), 1)
    density = 0.97 * density + 0.03 * uniform
    density /= np.maximum(density.sum(-1, keepdims=True), 1e-30)
    support = np.exp(-(delta**2) / 2)
    strength = np.log(abs(iq))
    phase = np.angle(iq[index] * iq[piv, None, None].conj())
    features = np.stack(
        [
            delta.clip(0, 3),
            support,
            dt[:, None, :] / T + np.zeros_like(delta),
            support * strength[index].clip(0, 4),
            support * np.cos(phase),
            support * np.sin(phase),
        ],
        -1,
    )
    return features.astype("f"), density.astype("f"), slots


def examples(batch, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for t, xy, iq, label, *_ in batch:
        piv = rng.choice(len(t), min(28, len(t)), replace=False)
        x, d, slots = candidates((t, xy, iq), piv)
        good = (slots >= 0) & (label[slots] >= 0)
        match = good[None] & (label[piv, None, None] == label[slots][None])
        mass = (d * match[:, None]).sum(-1)
        samples.append(
            (x, match.any(-1), np.log(mass.clip(1e-8)), t[piv, None] != np.arange(T))
        )
    return tuple(
        torch.tensor(np.concatenate(items), dtype=torch.float32)
        for items in zip(*samples)
    )


def model(ch):
    return torch.nn.Sequential(
        torch.nn.Linear(ch * T, 48),
        torch.nn.SiLU(),
        torch.nn.Linear(48, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, T + 1),
    )


def loss(output, present, lp, mask):
    score = output[:, :, 0].log_softmax(1)
    hit = output[:, :, 1:]
    obs = present[:, None, :]
    # One latent velocity is shared by all frames, including through misses.
    term = obs * (hit + lp) - torch.nn.functional.softplus(hit)
    return -(score + (term * mask[:, None, :]).sum(2)).logsumexp(1).mean()


def fit(data, ch):
    torch.manual_seed(127)
    net = model(ch)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    x, *ys = data
    x = x[:, :, :, :ch].flatten(2).contiguous()
    curve = []
    for epoch in range(22):
        total = 0.0
        for i in torch.randperm(len(x)).split(256):
            l = loss(net(x[i]), *(a[i] for a in ys))
            opt.zero_grad()
            l.backward()
            opt.step()
            total += len(i) * l.item()
        curve.append(total / len(x))
    return net, curve


@torch.no_grad()
def predict(net, ch, x):
    a = net(torch.from_numpy(x[..., :ch]).flatten(2)).numpy()
    return softmax(a[:, :, 0], axis=1), a[:, :, 1:]


def sample(t, params, density, slots, seed, bias, n):
    # Random priority, then one latent line and one complete categorical
    # track per still-free pivot. Unavailable destinations become misses.
    rng = np.random.default_rng(seed)
    velocity, logits = params
    p = expit(logits + bias)
    strength = (velocity * p.sum(-1)).sum(-1)
    order = np.argsort(-(strength + rng.gumbel(size=(n, len(t)))), axis=1)
    taken = np.zeros((n, len(t)), bool)
    out = np.full((n, len(t)), -1, int)
    ids = np.arange(n)
    u = rng.random((n, len(t), T + 1))
    nvel = velocity.shape[-1]
    for piv in order.T:
        use = ~taken[ids, piv]
        rows = ids[use]
        if len(rows) == 0:
            continue
        a = piv[use]
        z = u[rows, a]
        v = (z[:, 0, None] > np.cumsum(velocity[a], 1)).sum(1).clip(max=nvel - 1)
        cdf = np.cumsum(density[a, v], -1) * p[a, v, :, None]
        j = (z[:, 1:, None] >= cdf).sum(-1)
        cand = slots[np.arange(T), j.clip(max=11)]
        cand[(j == 12) | taken[rows[:, None], cand]] = -1
        cand[np.arange(len(a)), t[a]] = a
        index, col = np.where(cand >= 0)
        track = cand[index, col]
        rid = rows[index]
        taken[rid, track] = True
        pair = rid[1:] == rid[:-1]
        out[rid[:-1][pair], track[:-1][pair]] = track[1:][pair]
    return out


def score(t, label, q):
    answers = endpoints(t, q)
    rows = []
    for j, h in enumerate(H):
        n = np.searchsorted(t, T - h)
        r, c = np.where(
            (t[None, :] == t[:n, None] + h)
            & (label[None, :] == label[:n, None])
            & (label[:n, None] >= 0)
        )
        y = np.full(n, -1)
        y[r] = c
        dest = answers[:, j, :n]
        base = np.searchsorted(t, t[:n] + h)
        cls = lambda a: np.where(a < 0, 0, 1 + a - base)
        hist = np.zeros((n, 13))
        np.add.at(hist, (np.arange(n), cls(dest)), 1 / len(q))
        err = hist - np.eye(13)[cls(y)]
        hit = (dest >= 0) & (y == dest)
        # Check every visited identity for paths that reached the endpoint.
        u = np.broadcast_to(np.arange(n), dest.shape)
        clean = hit.copy()
        for _ in range(h):
            step = (u >= 0) & (t[u] < t[:n] + h)
            u = np.where(step, q[np.arange(len(q))[:, None], u], u)
            clean &= label[u] == label[:n]
        rows.append(
            [
                n,
                (y >= 0).sum(),
                (dest >= 0).sum() / len(q),
                hit.sum() / len(q),
                clean.sum() / len(q),
                (err**2).sum(),
                (err[:, 0] ** 2).sum(),
            ]
        )
    return np.array(rows)


def metrics(z):
    n, true, pred, hit, clean, se, sb = z.T
    return {
        k: v.tolist()
        for k, v in dict(
            n=n,
            truth=true / n,
            pred=pred / n,
            f1=2 * hit / (pred + true),
            strict=2 * clean / (pred + true),
            brier=se / n,
            binary=sb / n,
            gap=abs(true - pred) / n,
        ).items()
    }


def evaluate(batch, models, options, k, n):
    results = {(ch, b): np.zeros((len(H), 7)) for ch in models for b in options[ch]}
    for i, (t, xy, iq, label, *_) in enumerate(batch):
        x, d, slots = candidates((t, xy, iq), np.arange(len(t)))
        for ch, net in models.items():
            params = predict(net, ch, x)
            for b in options[ch]:
                q = sample(t, params, d, slots, 127000 + k * 1000 + i, b, n)
                results[ch, b] += score(t, label, q)
    return {ch: {b: metrics(results[ch, b]) for b in options[ch]} for ch in models}


def objective(row):
    return np.mean(
        np.array(row["brier"])
        + row["binary"]
        + 100 * (H / 8) ** 2 * np.square(row["gap"])
    )


def run(root):
    torch.set_num_threads(1)
    train = examples(scenes(root, 10, 128) + scenes(root, 11, 128), 127)
    models = {}
    out = dict(models={}, movies={})
    for ch in [3, 4, 6]:
        net, curve = fit(train, ch)
        models[ch] = net
        out["models"][ch] = dict(
            curve=curve, weights={k: v.tolist() for k, v in net.state_dict().items()}
        )
        print(ch, curve[0], curve[-1], flush=True)
    options = {ch: [-4, -3, -2, -1, 0, 1, 2, 3] for ch in models}
    dev = evaluate(scenes(root, 12, 128), models, options, 12, 24)
    chosen = {ch: [min(dev[ch], key=lambda b: objective(dev[ch][b]))] for ch in models}
    out.update(dev=dev, bias=chosen)
    print(chosen, flush=True)
    for k in TEST:
        results = evaluate(scenes(root, k, 64), models, chosen, k, 48)
        out["movies"][str(k)] = {
            str(ch): row[chosen[ch][0]] for ch, row in results.items()
        }
        print(
            k,
            [(r["brier"][-1], r["f1"][-1]) for r in out["movies"][str(k)].values()],
            flush=True,
        )
    (OUT / "path_decoder.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
