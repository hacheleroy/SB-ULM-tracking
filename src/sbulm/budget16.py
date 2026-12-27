"""Transfer learned cycles to 16 tracks under a shared CPU allowance."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from . import collective as co, long_crowd as lc, transition_learning as tl
from .association_bridge import OUT


def features(m):
    # Each feature is invariant to a permutation of the prefix rows.
    a = m.log_softmax(-1)
    p = a.softmax(-2)
    q = (a.log_softmax(-2).log_softmax(-1)).softmax(-2)
    return torch.stack(
        [
            1 - p.square().sum(-2),
            1 - q.square().sum(-2),
            1 - a.exp().amax(-2),
            1 - q.amax(-2),
        ],
        -1,
    )


def train(folder):
    examples = []
    for i in (10, 11, 12):
        p, y, m, _, h = tl.setup(folder, i, True)
        rng = torch.Generator().manual_seed(411 + i)
        for rev in (False, True):
            h, _ = tl.sweep(y, m, h, p, rng, rev, torch.zeros(3), examples)
    x = torch.cat(examples).double()
    x = x[co.gain(x).amax(1) > -12]
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(170))[:4096]]
    q = co.exact(x).view(-1, 8, 8)
    target = (1 - q.square().sum(-2)).flatten()
    X = features(x).flatten(0, 1)
    w = torch.linalg.solve(X.T @ X + torch.eye(4), X.T @ target)
    print(w, flush=True)
    (folder / "screen16.json").write_text(json.dumps(w.tolist()))


class Blocks:
    def __init__(self, selector):
        self.selector = selector
        self.move = co.Move()

    def __call__(self, m, h, rng, w):
        u = torch.rand(h.shape, generator=rng, dtype=m.dtype)
        if self.selector is not None:
            score = features(m) @ self.selector
            u = score - 0.075 * (-u.clamp_min(1e-15).log()).log()
        ix = u.argsort(1, descending=True).reshape(-1, 2, 8)
        sub = m[
            torch.arange(len(m))[:, None, None, None],
            ix[:, :, :, None],
            ix[:, :, None, :],
        ]
        cur = h.gather(1, ix.flatten(1)).reshape(-1, 8)
        prop, count = self.move(sub.reshape(-1, 8, 8), cur, rng, w)
        return h.scatter(1, ix.flatten(1), prop.reshape(-1, 16)), count


class Dense:
    def __init__(self):
        self.p, self.d = co.design(16)

    def weights(self, m, w):
        g = co.gain(m, self.d)
        return torch.cat([tl.rates(g[:, :120], w[0]), tl.rates(g[:, 120:], w[1])], 1)

    def __call__(self, m, h, rng, w):
        a = self.weights(m, w)
        z = 1 + a.sum(-1)
        r = torch.rand(len(h), generator=rng, dtype=m.dtype)
        j = (a.cumsum(1) < (r * z)[:, None]).sum(1)
        p = self.p[j % len(self.p)]
        alt = m.gather(1, p[:, :, None].expand_as(m))
        zp = 1 + self.weights(alt, w).sum(1)
        ok = (j < len(self.p)) & (
            torch.rand(len(h), generator=rng, dtype=m.dtype) * zp < z
        )
        return torch.where(ok[:, None], h.gather(1, p), h), int(ok.sum())


def scenes(pool, seed, b=12, T=128):
    y, v, h = lc.simulate(seed, b * 2, T, pool)
    y, v, h = [torch.cat(a.chunk(2), 2) for a in (y, v, h)]
    h[:, :, 8:] += 8
    rng = torch.Generator().manual_seed(seed + 3)
    y[..., :2] += (
        torch.randn(y[..., :2].shape, generator=rng)
        * v[..., None]
        * np.sqrt(0.13**2 - 0.065**2)
    )
    order = (torch.rand(v.shape, generator=rng) + 2 * (~v)).argsort(-1)
    order[:, 0] = torch.arange(16)
    return (
        y.gather(2, order[..., None].expand_as(y)),
        v.gather(2, order),
        h.gather(2, order),
    )


def initialize(y, v, seed, k=12):
    theta = torch.tensor(
        json.loads((OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    rng = torch.Generator().manual_seed(seed)
    b, T, n = v.shape
    y, v = [x.repeat_interleave(k, 0) for x in (y, v)]
    st = lc.initial(y[:, 0])
    hist = [torch.arange(n).expand(b * k, n)]
    for t in range(1, T):
        nxt = min(t + 1, T - 1)
        f = lc.pair_features(
            *st,
            y[:, t],
            y[:, nxt],
            v[:, nxt] if nxt != t else torch.zeros_like(v[:, t]),
        )
        score = lc.balance(f @ theta, v[:, t])
        noisy = score - torch.empty_like(score).exponential_(generator=rng).log()
        used = torch.zeros_like(v[:, t])
        rows = []
        for j in range(n):
            z = noisy[:, j].masked_fill(used, -torch.inf).argmax(1)
            used.scatter_(1, z[:, None], True)
            rows.append(z)
        hist.append(torch.stack(rows, 1))
        st = lc.update(*st, y[:, t], v[:, t], hist[-1])
    return torch.stack(hist, 1).view(b, k, T, n).transpose(1, 2).contiguous()


def run(folder, mouse, budget=6.0):
    assert torch.get_num_threads() == 1
    pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    y, v, ids = scenes(pool, 61000 + mouse)
    params = json.loads((folder / "motion_fit.json").read_text())
    w = json.loads((OUT / "cycles.json").read_text())
    weights = torch.tensor(w["weights"], dtype=torch.double)
    selector = torch.tensor(
        json.loads((folder / "screen16.json").read_text()), dtype=torch.double
    )
    h = initialize(y, v, 62000 + mouse)
    methods = [
        ("Pairs", tl.move, torch.tensor(w["pair_weights"], dtype=torch.double)),
        ("Dense", Dense(), weights),
        ("Random", Blocks(None), weights),
        ("Ranked", Blocks(selector), weights),
    ]
    result = {"truth": ids[:, -1], "budget": budget, "init": h[:, -1].clone()}
    for key, step, pars in methods[mouse % 4 :] + methods[: mouse % 4]:
        rng = torch.Generator().manual_seed(63000 + mouse)
        z = h
        frames = []
        elapsed = 0
        for j in range(64):
            cpu = time.process_time()
            z, num = tl.sweep(y, v, z, params, rng, bool(j % 2), pars, step=step)
            elapsed += time.process_time() - cpu
            frames.append((elapsed, z[:, -1].clone(), num))
            if elapsed > budget and j >= 1:
                break
        result[key] = frames
        print(mouse, key, len(frames), round(elapsed, 3), flush=True)
    torch.save(result, folder / f"scale{mouse}.pt")
    # Independent finite bank, with another starting randomization.
    z = initialize(y, v, 64000 + mouse)
    rng = torch.Generator().manual_seed(65000 + mouse)
    for j in range(16):
        z, _ = tl.sweep(y, v, z, params, rng, bool(j % 2), methods[0][2])
    torch.save(z[:, -1].clone(), folder / f"ref16_{mouse}.pt")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        train(folder)
    else:
        run(folder, int(sys.argv[2]))
