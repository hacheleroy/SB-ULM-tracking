"""Learn reversible two- and three-track moves against exact cut marginals."""

import itertools as it
from pathlib import Path
import sys, json, time
import numpy as np
import torch
from . import transition_learning as tl


def design(n):
    rows = []
    for size in (2, 3):
        for c in it.combinations(range(n), size):
            for shift in range(1, size):
                p = torch.arange(n)
                p[list(c)] = torch.tensor(c[shift:] + c[:shift])
                rows.append(p)
    p = torch.stack(rows)
    # Contribution at (new row, column) minus the old diagonal.
    d = torch.nn.functional.one_hot(p, n).transpose(1, 2) - torch.eye(n)
    return p, d.flatten(1).double().contiguous()


P, D = design(8)


def gain(m, d=D):
    return m.flatten(-2) @ d.T


def rates(g, w):
    # Each cycle and its inverse have the same order.
    x = g.abs().log1p().clamp_max(5)
    assert w.shape == (2, 3)
    a, b, c = w[0]
    r = a + x * (b + c * x)
    a, b, c = w[1]
    y = x[..., 28:]
    r[..., 28:] = a + y * (b + c * y)
    return g.sigmoid() * r.clamp(-5, 6).exp()


def exact(m):
    n = m.size(-1)
    perms = torch.tensor(list(it.permutations(range(n))))
    X = torch.nn.functional.one_hot(perms, n).transpose(1, 2).flatten(1).to(m)
    return torch.cat([((x.flatten(1) @ X.T).softmax(-1) @ X) for x in m.split(128)])


def accepted(g, gr, w):
    a = rates(g, w)
    return a / (1 + torch.maximum(a.sum(-1, keepdim=True), rates(gr, w).sum(-1)))


def train(folder):
    examples = []
    for i in (10, 11, 12):
        p, y, m, _, h = tl.setup(folder, i, True)
        rng = torch.Generator().manual_seed(411 + i)
        for rev in (False, True):
            h, _ = tl.sweep(y, m, h, p, rng, rev, torch.zeros(3), examples)
    x = torch.cat(examples).double()
    x = x[gain(x).amax(1) > -12]
    rng = torch.Generator().manual_seed(170)
    x = x[torch.randperm(len(x), generator=rng)[:4096]]
    target = exact(x) - torch.eye(8).flatten()
    state = rng.get_state()
    for count, name in [(28, "pairs"), (140, "cycles")]:
        rng.set_state(state)
        fit(x, target, rng, count, folder / (name + ".json"))


def fit(x, target, rng, count, path):
    w = torch.zeros((2, 3), dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.048)
    for i in range(180):
        j = torch.randint(len(x), (48,), generator=rng)
        g = gain(x[j], D[:count])
        gr = gain(x[j][:, P[:count]], D[:count])
        a = accepted(g, gr, w)
        # Expected squared error to a sample from the full cut conditional,
        # dropping its irreducible variance. TV penalizes residual marginal bias.
        diff = a @ D[:count] - target[j]
        loss = diff.square().sum(1).mean() + 0.2 * diff.abs().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(w, loss.item(), flush=True)
    path.write_text(json.dumps(w.tolist()))


class Move:
    def __init__(self):
        self.triples = 0

    def __call__(self, m, current, rng, w):
        a = rates(gain(m), w)
        z = 1 + a.sum(1)
        u = torch.rand((len(z), 1), generator=rng, dtype=m.dtype)
        ix = (a.cumsum(1) < u * z[:, None]).sum(1)
        perm = P[ix % len(P)]
        r = m.gather(1, perm[:, :, None].expand_as(m))
        zr = 1 + rates(gain(r), w).sum(1)
        ok = (ix < len(P)) & (torch.rand(len(z), generator=rng, dtype=m.dtype) * zr < z)
        self.triples += int((ok & (ix >= 28)).sum())
        return torch.where(ok[:, None], current.gather(1, perm), current), int(ok.sum())


def run(folder, mouse):
    p, y, m, truth, h = tl.setup(folder, mouse)
    bank = torch.load(folder / f"bank{mouse}.pt", weights_only=True)
    assert torch.equal(bank["truth"], truth[:, 15::16])
    w = torch.tensor(
        json.loads((folder / "cycles.json").read_text()), dtype=torch.double
    )
    fixed = torch.tensor([np.log(16.0), 0, 0])
    variants = [
        ("Pairs", tl.move, fixed),
        ("Cycles", Move(), fixed.repeat(2, 1)),
        ("Fit", Move(), w),
        (
            "FitPairs",
            tl.move,
            torch.tensor(
                json.loads((folder / "pairs.json").read_text())[0], dtype=torch.double
            ),
        ),
    ]
    results = {}
    for tag, step, params in variants[mouse % 4 :] + variants[: mouse % 4]:
        rng = torch.Generator().manual_seed(mouse + 27200)
        z = h[:, :, :24].contiguous()
        start = time.perf_counter()
        moves = 0
        for j in range(4):
            z, count = tl.sweep(y, m, z, p, rng, bool(j % 2), params, step=step)
            moves += count
            if j % 2:
                elapsed = time.perf_counter() - start
                key = tag + str((j + 1) // 2)
                results[key] = dict(
                    h=z[:, 15::16].clone(),
                    seconds=elapsed,
                    moves=moves / 576,
                    triples=getattr(step, "triples", 0) / 576,
                )
                print(
                    mouse, key, elapsed, moves, getattr(step, "triples", 0), flush=True
                )
    torch.save(results, folder / f"cycles{mouse}.pt")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        train(folder)
    else:
        run(folder, int(sys.argv[2]))
