"""Discrete trajectory transport distilled from an exact chain sampler."""

import itertools, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

OUT = Path("results/long_bridge")
PERM = torch.tensor(list(itertools.permutations(range(4))))
K = len(PERM)
STEPS = 4
TAGS = [
    "Initial",
    "Initial + Gibbs",
    "Two Gibbs",
    "Local BP",
    "One step",
    "Flow",
    "Flow + Gibbs",
    "Exact draws",
]


def scenes(n, seed, T=32):
    g = torch.Generator().manual_seed(seed)
    normal = lambda: torch.randn(n, 4, 2, generator=g)
    x = normal() * 0.42
    v = normal() * 0.105
    rho = 0.90
    y = []
    for j in range(T):
        # A weak common restoring force keeps paths in the field of view.
        v = rho * v - 0.019 * x + 0.045 * normal()
        x = x + v
        p = torch.rand(n, 4, generator=g).argsort(1)
        y.append((x + 0.022 * normal()).gather(1, p[..., None].expand(n, 4, 2)))
    return torch.stack(y, 1)


def factors(y):
    # Link permutation maps old detection to new detection. Align incoming
    # and outgoing velocities in the order of the middle frame.
    a = y[:, 1:, PERM] - y[:, :-1, None]
    b = y[:, 1:, None] - y[:, :-1, PERM.argsort(1)]
    unary = -0.5 * (a / 0.16).square().sum((-1, -2))
    pair = -0.5 * ((b[:, :-1, :, None] - a[:, 1:, None]) / 0.096).square().sum((-1, -2))
    return unary, pair


def cat(p, n):
    return torch.multinomial(p.reshape(-1, p.shape[-1]), n, replacement=True).view(
        *p.shape[:-1], n
    )


def messages(u, pair):
    alpha = [u[:, 0].log_softmax(-1)]
    for j in range(1, u.size(1)):
        alpha.append(
            (
                u[:, j] + torch.logsumexp(alpha[-1][:, :, None] + pair[:, j - 1], 1)
            ).log_softmax(-1)
        )
    return torch.stack(alpha, 1)


def exact(u, pair, n):
    a = messages(u, pair)
    # Backward conditional indexed by the next permutation.
    back = (a[:, :-1, :, None] + pair).transpose(-1, -2).softmax(-1)
    h = [cat(a[:, -1].exp(), n)]
    b = torch.arange(len(u))[:, None]
    for j in reversed(range(back.size(1))):
        h.append(cat(back[b, j, h[-1]], 1).squeeze(-1))
    return torch.stack(h[::-1], -1)


def initial(u, n):
    return cat(u.softmax(-1), n).transpose(1, 2)


def pad(a, left):
    return torch.nn.functional.pad(a, (0, 0, int(left), int(not left)))


def base(u, pair):
    # Two local sum-product iterations, shared across every generated path.
    L = R = torch.zeros_like(u)
    features = [u.log_softmax(-1)]
    for _ in range(2):
        L = pad(torch.logsumexp((u + L)[:, :-1, :, None] + pair, 2), True)
        R = pad(torch.logsumexp((u + R)[:, 1:, None, :] + pair, 3), False)
        features.append((u + L + R).log_softmax(-1))
    return torch.stack(features, -1).clamp_min(-16.0) / 4


def neighbors(pair, h):
    b = torch.arange(len(h))[:, None, None]
    j = torch.arange(h.size(-1) - 1)
    return pad(pair[b, j, h[:, :, :-1]], True) + pad(
        pair.transpose(-1, -2)[b, j, h[:, :, 1:]], False
    )


def gibbs(u, pair, h):
    h = h.clone()
    for parity in [0, 1]:
        ll = u[:, None] + neighbors(pair, h)
        h[:, :, parity::2] = cat(ll[:, :, parity::2].softmax(-1), 1).squeeze(-1)
    return h


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, u, pair, x, h, t):
        ll = (u[:, None] + neighbors(pair, h)).log_softmax(-1).clamp_min(-16.0) / 4
        state = torch.nn.functional.one_hot(h, K).float()
        other = torch.stack([ll, state, torch.ones_like(ll) * t], -1)
        z = torch.cat([x[:, None].expand(*ll.shape, 3), other], -1)
        return self.net(z).squeeze(-1)


def train(u, pair, target):
    model = Velocity()
    x = base(u, pair)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    curve = []
    for epoch in range(36):
        losses = []
        for i in torch.randperm(len(u)).split(16):
            goal = target[i, torch.randint(target.size(1), (len(i),))][:, None]
            t = torch.randint(STEPS, (len(i), 1, 1, 1)) / STEPS
            # Interpolate complete links. Each replacement stays bijective.
            h = torch.where(
                torch.rand(goal.shape) < t.squeeze(-1), goal, initial(u[i], 1)
            )
            pred = model(u[i], pair[i], x[i], h, t)
            loss = nn.functional.cross_entropy(pred.flatten(0, 2), goal.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
    return model.eval(), curve


def flow(model, u, pair, n, steps):
    x = base(u, pair)
    h = initial(u, n)
    for j in range(steps):
        logits = model(u, pair, x, h, j / steps)
        end = cat(logits.softmax(-1), 1).squeeze(-1)
        h = torch.where(torch.rand(h.shape) < 1 / (steps - j), end, h)
    return h


def identities(h):
    x = torch.arange(4).expand(*h.shape[:2], 4)
    path = []
    for a in h.unbind(-1):
        x = PERM[a].gather(2, x)
        path.append(x)
    return torch.stack(path, 2)


def probs(a, n):
    b, k, *shape = a.shape
    p = torch.zeros((b, *shape, n))
    return p.scatter_add_(
        -1,
        a.movedim(1, -1),
        torch.full_like(a.movedim(1, -1), 1 / k, dtype=torch.float),
    )


def metrics(a):
    x = identities(a)
    return probs(x, 4), probs(a, K), probs(a[:, :, :-1] * K + a[:, :, 1:], K * K)


def score(a, ref):
    p, q, r = metrics(a)
    err = lambda x, y: 0.5 * (x - y).abs().sum(-1)
    return dict(
        identity=err(p, ref[0]).mean((1, 2)).tolist(),
        end=err(p[:, -1], ref[0][:, -1]).mean(1).tolist(),
        link=err(q, ref[1]).mean(1).tolist(),
        pair=err(r, ref[2]).mean(1).tolist(),
    )


def run():
    torch.set_num_threads(1)
    torch.manual_seed(5401)
    u, pair = factors(scenes(192, 5402))
    start = time.process_time()
    teacher = exact(u, pair, 256)
    prep = time.process_time() - start
    start = time.process_time()
    net, curve = train(u, pair, teacher)
    out = dict(
        teacher=prep,
        fit=time.process_time() - start,
        loss=curve,
        weights={k: v.tolist() for k, v in net.state_dict().items()},
        rows=[],
    )
    print(prep, out["fit"], curve[0], curve[-1], flush=True)
    with torch.no_grad():
        for i in range(8):
            u, pair = factors(scenes(8, 5410 + i))
            start = time.process_time()
            a = exact(u, pair, 4096)
            row = dict(teacher=time.process_time() - start)
            ref = metrics(a)
            row["repeat"] = score(exact(u, pair, 4096), ref)
            n = 32
            funcs = [
                lambda: initial(u, n),
                lambda: gibbs(u, pair, initial(u, n)),
                lambda: gibbs(u, pair, gibbs(u, pair, initial(u, n))),
                lambda: initial(4 * base(u, pair)[..., -1], n),
                lambda: flow(net, u, pair, n, 1),
                lambda: flow(net, u, pair, n, STEPS),
                lambda: gibbs(u, pair, flow(net, u, pair, n, STEPS)),
                lambda: exact(u, pair, n),
            ]
            for j in np.roll(np.arange(len(TAGS)), i):
                start = time.process_time()
                sample = funcs[j]()
                row[TAGS[j]] = dict(
                    cpu=time.process_time() - start, **score(sample, ref)
                )
            out["rows"].append(row)
    extrapolate(out, net)
    for tag in TAGS + ["repeat"]:
        print(
            tag,
            {k: np.mean([r[tag][k] for r in out["rows"]]) for k in out["rows"][0][tag]},
        )
    (OUT / "transport_teacher.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


@torch.no_grad()
def extrapolate(out, net):
    # Reuse the frozen 32-frame weights with no retraining.
    torch.manual_seed(5477)
    out["long"] = []
    for i in range(4):
        u, pair = factors(scenes(4, 5480 + i, 128))
        target = metrics(exact(u, pair, 2048))
        r = {}
        n = 32
        for tag, h in [
            ("Initial", initial(u, n)),
            ("Two Gibbs", gibbs(u, pair, gibbs(u, pair, initial(u, n)))),
            ("Flow", flow(net, u, pair, n, 4)),
            ("Flow + Gibbs", gibbs(u, pair, flow(net, u, pair, n, 4))),
            ("Exact draws", exact(u, pair, n)),
        ]:
            r[tag] = score(h, target)
        out["long"].append(r)
    for k in out["long"][0]:
        print(k, np.mean([r[k]["identity"] for r in out["long"]]), flush=True)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["identity", "pair", "cpu"],
        ["Identity TV", "Adjacent-link TV", "CPU ms per movie"],
    ):
        vals = np.array([np.mean([r[t][key] for r in out["rows"]]) for t in TAGS])
        if key == "cpu":
            vals *= 125
        a.barh(
            np.arange(len(TAGS)),
            vals,
            color=[
                "#7b869a",
                "#596479",
                "#495d6e",
                "#a88239",
                "#bc6832",
                "#168e80",
                "#00695e",
                "#385fa0",
            ],
        )
        a.set(
            yticks=np.arange(len(TAGS)),
            yticklabels=TAGS if a == ax[0] else [],
            title=title,
        )
        a.invert_yaxis()
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "transport_teacher.png", dpi=165)


if __name__ == "__main__":
    run()
