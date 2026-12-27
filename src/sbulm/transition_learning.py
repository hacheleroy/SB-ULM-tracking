"""Learn balanced exchange rates by differentiating through all one-step outcomes."""

from pathlib import Path
import json, sys, time
import torch, numpy as np
from . import association_bridge as ab


def gains(m):
    i, j = torch.triu_indices(m.shape[-1], m.shape[-1], 1)
    return m[..., i, j] + m[..., j, i] - m[..., i, i] - m[..., j, j]


def rates(g, w):
    # Even modulation preserves the Barker forward/reverse ratio.
    x = g.abs().log1p().clamp_max(5)
    return g.sigmoid() * (w[0] + x * (w[1] + w[2] * x)).clamp(-5, 6).exp()


def accepted(m, w):
    n = m.shape[-1]
    i, j = torch.triu_indices(n, n, 1)
    perm = torch.arange(n).repeat(len(i), 1)
    perm[torch.arange(len(i)), i] = j
    perm[torch.arange(len(i)), j] = i
    g = gains(m)
    a = rates(g, w)
    z = 1 + a.sum(-1, keepdim=True)
    zr = 1 + rates(gains(m[:, perm]), w).sum(-1)
    return a / torch.maximum(z, zr)


def move(m, current, rng, w):
    i, j = torch.triu_indices(current.shape[1], current.shape[1], 1)
    rate = rates(gains(m), w)
    z = 1 + rate.sum(1)
    ix = (
        rate.cumsum(1)
        < torch.rand(len(z), generator=rng, dtype=z.dtype)[:, None] * z[:, None]
    ).sum(1)
    a, b = i[ix % len(i)], j[ix % len(i)]
    row = torch.arange(len(z))
    p = current.clone()
    p[row, a], p[row, b] = current[row, b], current[row, a]
    alt = m.clone()
    alt[row, a], alt[row, b] = m[row, b], m[row, a]
    zp = 1 + rates(gains(alt), w).sum(1)
    take = (ix < len(i)) & (torch.rand(len(z), generator=rng, dtype=z.dtype) * zp < z)
    return torch.where(take[:, None], p, current), take.sum().item()


def sweep(obs, vis, hist, params, rng, reverse=False, w=None, collect=None, step=move):
    b, T, k, n = hist.shape
    h = hist.transpose(0, 1).reshape(T, b * k, n)
    y, m = (v.repeat_interleave(k, 0).transpose(0, 1) for v in (obs.double(), vis))
    raw, mask = ab.align(y, m, h)
    R = ab.sample_noise(raw, mask, params, rng)
    moves = 0
    if reverse:
        raw, mask, h = (v.flip(0) for v in (raw, mask, h))
    f, r = ab.dynamics(params, reverse), ab.dynamics(params, not reverse)
    st = ab.initial(raw[0], params[0])
    right = [None] * T
    for t in range(T - 1, 0, -1):
        st, _ = ab.observe(ab.predict(st, r), raw[t], mask[t], R)
        right[t] = st
    left, _ = ab.observe(ab.initial(raw[0], params[0]), raw[0], mask[0], R)
    current = torch.arange(n).expand(b * k, n)
    seq = [h[0]]
    for t in range(1, T):
        pred = ab.predict(left, f)
        logp = ab.joins(pred, right[t], params, t == (1 if reverse else T - 1))
        m = logp.gather(1, current[:, :, None].expand_as(logp))
        if collect is not None:
            collect.append(m.float())
        current, num = step(m, current, rng, w)
        moves += num
        seq.append(current.gather(1, h[t]))
        z, ok = ab.align(raw[t], mask[t], current)
        left, _ = ab.observe(pred, z, ok, R)
    out = torch.stack(seq, 1).reshape(b, k, T, n).transpose(1, 2)
    return (ab.anchor(out.flip(1)) if reverse else out), moves


def setup(folder, mouse, train=False):
    p = json.loads((folder / "motion_fit.json").read_text())
    pool = ab.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    theta = torch.Tensor(
        json.loads((ab.OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    seed = (31000 if train else 27000) + mouse
    y, m, truth = ab.simulate(seed, 12 if train else 24, 128, pool)
    e = torch.randn(
        y[..., :2].shape, generator=torch.Generator().manual_seed(seed + 500)
    )
    y[..., :2] += (
        m[..., None] * e * np.sqrt((0.16 if mouse >= 17 else 0.13) ** 2 - 0.065**2)
    )
    h = ab.correct(
        y,
        m,
        ab.paths(y, m, theta, count=8 if train else 48, seed=seed + 100),
        torch.Tensor([0.5, 0.5, 1.0, 6.66, 0.5]),
    )
    return p, y, m, truth, h


def train(folder):
    examples = []
    for mouse in [10, 11, 12]:
        p, y, m, _, h = setup(folder, mouse, True)
        rng = torch.Generator().manual_seed(411 + mouse)
        for rev in [False, True]:
            h, _ = sweep(y, m, h, p, rng, rev, torch.zeros(3), examples)
    x = torch.cat(examples)
    x = x[gains(x).amax(1) > -12]
    rng = torch.Generator().manual_seed(842)
    w = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.045)
    for _ in range(260):
        a = x[torch.randint(len(x), (192,), generator=rng)]
        # Reward mobility and accepted upward moves during warmup.
        reward = 1 + 2 * torch.tanh(gains(a).relu() / 6)
        loss = -(accepted(a, w) * reward).sum(1).mean() + 0.0005 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(len(x), w, flush=True)
    (folder / "kernel.json").write_text(json.dumps(w.tolist()))


def run(folder, mouse):
    p, y, m, truth, h = setup(folder, mouse)
    ref = torch.load(folder / f"bank{mouse}.pt", weights_only=True)
    assert torch.equal(truth[:, 15::16], ref["truth"])
    w = torch.tensor(
        json.loads((folder / "kernel.json").read_text()), dtype=torch.float64
    )
    results = {}
    for tag, pars in [
        ("Barker", torch.zeros_like(w)),
        ("Fast", torch.tensor([np.log(16.0), 0.0, 0.0])),
        ("Learned", w),
    ]:
        rng = torch.Generator().manual_seed(27200 + mouse)
        z = h
        moves = 0
        start = time.perf_counter()
        for j in range(4):
            z, a = sweep(y, m, z, p, rng, j % 2 == 1, pars)
            moves += a
            if j % 2:
                r = j // 2 + 1
                if tag == "Barker":
                    assert torch.equal(z[:, 15::16], ref[r])
                results[tag + str(r)] = dict(
                    paths=z[:, 15::16, :24].clone(),
                    moves=moves / (24 * 48),
                    time=time.perf_counter() - start,
                )
                print(mouse, tag, r, moves, flush=True)
    torch.save(results, folder / f"kernel{mouse}.pt")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        train(folder)
    else:
        run(folder, int(sys.argv[2]))
