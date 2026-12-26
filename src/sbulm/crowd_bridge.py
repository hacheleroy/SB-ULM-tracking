"""Learn a three-frame conditional association law without enumerating permutations."""

import sys, json
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.special import i0e, i1e
from scipy.optimize import brentq
import torch
from torch import nn
import matplotlib.pyplot as plt
from .long_bridge import phases, OUT


def scenes(g, b, n, pool, k):
    # Observed positions at all three times. Only endpoint phases are available.
    centre = g.normal(0, 0.20, (b, n, 2))
    velocity = g.normal(0, 0.18, (b, n, 2))
    x = (
        centre[:, None]
        + np.arange(-1, 2)[None, :, None, None] * velocity[:, None]
        + g.normal(0, 0.12, (b, 3, n, 2))
    )
    phi = g.uniform(-np.pi, np.pi, (b, n))
    pairs = np.concatenate([np.stack([a[:-1], a[1:]], 1) for a in pool if len(a) >= 2])
    end = phi + pairs[g.integers(len(pairs), size=(b, n))].sum(-1)
    j, h = g.random((2, b, n)).argsort(-1)
    batch = np.arange(b)[:, None]
    u = x[:, 1][batch, j][:, None, :, :] - x[:, 0, :, None, :]
    v = x[:, 2][batch, h][:, None, :, :] - x[:, 1][batch, j][:, :, None, :]
    speed = (u**2).sum(-1)[:, :, :, None] + (v**2).sum(-1)[:, None]
    acc = ((v[:, None] - u[:, :, :, None]) ** 2).sum(-1)
    gap = brentq(lambda z: i1e(z) / i0e(z) - (i1e(k) / i0e(k)) ** 2, 0, 500)
    score = (
        -0.5 * (speed / 0.36**2 + acc / 0.30**2)
        + gap * (np.cos(end[batch, h][:, None, :] - phi[:, :, None]) - 1)[:, :, None]
    )
    return torch.tensor(score, dtype=torch.float64), h.argsort(-1)


@lru_cache(None)
def subsets(n, m):
    sets = list(combinations(range(n), m))
    rank = {s: i for i, s in enumerate(combinations(range(n), m - 1))}
    return torch.tensor(sets), torch.tensor(
        [[rank[s[:a] + s[a + 1 :]] for a in range(m)] for s in sets]
    )


def exact(score):
    # Dynamic programming over subsets of still available middle and exit indices.
    s = score.detach().double().requires_grad_()
    b, n = s.shape[:2]
    z = s.new_zeros(b, 1, 1)
    for m in range(1, n + 1):
        ids, sub = subsets(n, m)
        candidate = lambda a, i: a[:, i[:, None, :, None], i[None, :, None, :]]
        logits = candidate(s[:, n - m], ids) + candidate(z, sub)
        z = torch.logsumexp(logits, (-1, -2))
    joint = torch.autograd.grad(z.sum(), s)[0]
    return joint.sum(2), joint[:, 0]


class Balance(nn.Module):
    """Unroll five cycles of learned, damped log-marginal corrections."""

    def __init__(self):
        super().__init__()
        self.temp = nn.Parameter(torch.zeros(()))
        self.step = nn.Parameter(torch.ones(5, 3))

    def forward(self, s):
        x = s * self.temp.exp()
        for row in self.step:
            for a, dims in zip(row, [(2, 3), (1, 3), (1, 2)]):
                x = x - a * torch.logsumexp(x, dims, keepdim=True)
        return x[:, 0]


def train(pool, k):
    g = np.random.default_rng(451)
    model = Balance()
    opt = torch.optim.Adam(model.parameters(), lr=0.025)
    batches = []
    for n in (2, 3, 4, 5):
        for _ in range(8):
            s, _ = scenes(g, 64, n, pool, k)
            batches.append((s.float(), exact(s)[1].float()))
    for _ in range(12):
        for i in g.permutation(len(batches)):
            s, y = batches[i]
            out = model(s).flatten(1).log_softmax(1)
            loss = -(out * y.flatten(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def draw(s, model, seed=791, count=128):
    # Each complete proposal is a pair of bijections. Correct its joint density.
    b, n = s.shape[:2]
    g = torch.Generator().manual_seed(seed)
    j = h = torch.arange(n).expand(b * count, n)
    idx = torch.arange(b).repeat_interleave(count)
    row = torch.arange(len(idx))
    lw = torch.zeros(len(idx), dtype=torch.float64)
    exits = []
    for i in range(n):
        m = n - i
        t = s[
            idx[:, None, None, None],
            torch.arange(i, n)[None, :, None, None],
            j[:, None, :, None],
            h[:, None, None, :],
        ]
        logits = t[:, 0] if model is None else model(t.float()).double()
        lp = logits.flatten(1).log_softmax(1)
        pick = torch.multinomial(lp.exp(), 1, generator=g).flatten()
        a, c = pick // m, pick % m
        lw += t[row, 0, a, c] - lp[row, pick]
        exits.append(h[row, c])
        remove = lambda x, u: x[torch.arange(m)[None] != u[:, None]].reshape(
            len(idx), m - 1
        )
        j, h = remove(j, a), remove(h, c)
    w = lw.reshape(b, count).softmax(-1)
    ids = torch.stack(exits, 1).reshape(b, count, n)
    return (w[:, :, None, None] * torch.eye(n)[ids]).sum(1), 1 / (w**2).sum(-1)


def study(folder):
    pools = {m: phases(np.load(folder / f"iq{m}.npy"), 3) for m in (10, 11, 12)}
    k = pools[10][1]["kappa"]
    model = train(pools[10][0], k)
    rows = {}
    for n in [3, 5, 6, 8]:
        for mouse in (11, 12):
            g = np.random.default_rng(8012 + 100 * mouse + n)
            allvals = {key: [] for key in ["local", "balanced", "learned"]}
            for _ in range(6):
                s, y = scenes(g, 8, n, pools[mouse][0], k)
                ref, _ = exact(s)
                seed = int(g.integers(10000000))
                for label, net in zip(allvals, [None, Balance(), model]):
                    p, ess = draw(s, net, seed)
                    tv = abs(p - ref).sum(-1).mean(1) / 2
                    loss = lambda a: ((a - torch.eye(n)[y]) ** 2).sum(-1).mean(1)
                    allvals[label].extend(
                        torch.stack([tv, ess, loss(p), loss(ref)], 1).tolist()
                    )
            metrics = {}
            for name, v in allvals.items():
                tv, ess, br, exact_br = np.array(v).T
                metrics[name] = dict(
                    tv=tv.mean(),
                    median_ess=np.median(ess),
                    brier=br.mean(),
                    reference_brier=exact_br.mean(),
                )
            rows[f"{mouse}_{n}"] = metrics
            print(mouse, n, metrics, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "crowd.json").write_text(
        json.dumps(
            dict(
                scenes_per_cell=48,
                paths=128,
                temperature=model.temp.exp().item(),
                step=model.step.tolist(),
                scores=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.55), layout="constrained")
    for axis, key, title, unit in zip(
        ax,
        ["tv", "median_ess"],
        ["A   Exit probabilities", "B   Weight concentration"],
        ["Mean total variation", "Median ESS out of 128"],
    ):
        for name, c in zip(metrics, ["#b6522a", "#426183", "#087f70"]):
            for mouse, style in [(11, "o-"), (12, "s--")]:
                axis.plot(
                    [3, 5, 6, 8],
                    [rows[f"{mouse}_{n}"][name][key] for n in [3, 5, 6, 8]],
                    style,
                    color=c,
                    ms=4,
                    label=name.title() if mouse == 11 else None,
                )
        axis.set(
            xlabel="Simultaneous targets", ylabel=unit, title=title, xticks=[3, 5, 6, 8]
        )
        axis.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "crowd.png", dpi=150)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
