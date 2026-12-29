"""Random-order transport from singleton tracks to disjoint path covers."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .life_bridge import (
    OUT,
    train_detector,
    track,
    movies,
    prepare,
    fit,
    gibbs,
    metrics,
)


@torch.no_grad()
def encode(net, row):
    (a, i, j, f, y), det, ids, alive = row
    z = net(a, i, j, f)[0]
    d = f[:, -2:] / f[:, 1:2]
    n = len(a)
    target = torch.full((n,), n, dtype=torch.long)
    target[i[y]] = j[y]
    # Sentinel n denotes no successor. Retain the restricted target for scoring.
    return (n, i, j, d, torch.cat([f, z[:, None]], 1)), target, row


def features(g, links, done):
    n, i, j, d, x = g
    # links and done describe an entire partial cover for each sample.
    b = len(done)
    assigned = links[:, i] == j
    incoming = torch.zeros(b, n, 2)
    outgoing = torch.zeros_like(incoming)
    vel = assigned[..., None] * d
    incoming.index_add_(1, j, vel)
    outgoing.index_add_(1, i, vel)
    used = torch.zeros(b, n + 1, dtype=torch.bool).scatter_(1, links, True)
    free = ~used[:, j]
    allowed = free & ~done[:, i]
    # Mass of competitors for the same destination.
    mass = allowed * x[:, -1].clamp(-15, 15).exp()
    total = torch.ones(b, n).index_add_(1, j, mass)
    q = done.float().mean(1, keepdim=True).expand_as(allowed)
    u, v = incoming[:, i], outgoing[:, j]
    extra = torch.stack(
        [
            q,
            total[:, j].log(),
            (d - u).norm(dim=2),
            (d - v).norm(dim=2),
            used[:, i].float(),
            done[:, j].float(),
        ],
        2,
    )
    return torch.cat([x.expand(b, -1, -1), u, v, extra], 2), allowed


def transition():
    return nn.Sequential(
        nn.Linear(23, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def train(net, data):
    torch.manual_seed(650)
    model = transition()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(1200):
        g, y, _ = data[torch.randint(len(data), ()).item()]
        n, i, j, _, _ = g
        # Reveal a random fraction of sources along a supervised merge path.
        done = torch.rand(3, n) < torch.rand(3, 1)
        links = torch.where(done, y, n)
        x, ok = features(g, links, done)
        z = model(x).squeeze(-1).clamp(-25, 25)
        den = torch.ones(3, n).index_add_(1, i, ok * z.exp())
        loss = (den.log().sum() - z[ok & (y[i] == j)].sum()) / (~done).sum().clamp_min(
            1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def generate(model, g, seed, temperature=1.0, count=16, rounds=5):
    n, i, j, _, _ = g
    rng = np.random.default_rng(seed)
    order = rng.random((count, n))
    done = torch.zeros(count, n, dtype=torch.bool)
    links = torch.full((count, n), n, dtype=torch.long)
    for k in range(rounds):
        active = (~done) & torch.tensor(order < (k + 1) / rounds)
        x, ok = features(g, links, done)
        # Gumbel-max over successor choices including termination.
        z = model(x).squeeze(-1).numpy() / temperature
        rank = z + rng.gumbel(size=z.shape) - rng.gumbel(size=(count, n))[:, i.numpy()]
        possible = ok.numpy() & active.numpy()[:, i.numpy()] & (rank > 0)
        s, e = np.where(possible)
        claimed = set()
        taken = set()
        accepted = []
        for a in np.argsort(-rank[s, e]):
            row, u, v = int(s[a]), int(i[e[a]]), int(j[e[a]])
            if (row, u) not in claimed and (row, v) not in taken:
                accepted.append((row, u, v))
                claimed.add((row, u))
                taken.add((row, v))
        if accepted:
            r, u, v = zip(*accepted)
            links[list(r), list(u)] = torch.tensor(v)
        done |= active
    return links.numpy()


def successors(path):
    n = len(path)
    prev = {}
    links = np.full(n, n)
    for j, key in enumerate(path):
        if key in prev:
            links[prev[key]] = j
        prev[key] = j
    return links


def paths(links):
    # Ordered by frame. Each accepted merge removes one track.
    b, n = links.shape
    p = np.tile(np.arange(n), (b, 1))
    for i in range(n):
        r = np.where(links[:, i] < n)[0]
        p[r, links[r, i]] = p[r, i]
    return p


def quality(links, target):
    b, n = links.shape
    p = np.zeros((n, n + 1))
    np.add.at(p, (np.arange(n)[None], links), 1 / b)
    confidence = p.max(1)
    correct = p.argmax(1) == target
    bins = np.minimum(9, (confidence * 10).astype(int))
    ece = np.abs(np.bincount(bins, weights=confidence - correct)).sum() / n
    return dict(
        brier=float(np.mean(1 + (p * p).sum(1) - 2 * p[np.arange(n), target])),
        disagreement=float((1 - (p * p).sum(1)).mean() * b / (b - 1)),
        ece=float(ece),
        distinct=len(np.unique(links, axis=0)),
        tracks=float((links == n).sum(1).mean()),
        track_sd=float((links == n).sum(1).std()),
    )


def assess(links, target, row):
    _, det, ids, alive = row
    q = quality(links, target.numpy())
    q["idf"] = float(
        np.mean([metrics(det, ids, p, alive)["idf"] for p in paths(links)])
    )
    return q


def evaluate(folder, detector, net):
    def get(mouse, n, b, seed):
        return [encode(net, r) for r in prepare(detector, folder, mouse, n, b, seed)]

    model = train(net, get(10, 9, 320, 630))
    val = get(10, 9, 48, 635)
    temps = [0.6, 1.0, 1.4]
    tune = {
        t: float(
            np.mean(
                [
                    quality(generate(model, g, k, t, 8), y.numpy())["brier"]
                    for k, (g, y, _) in enumerate(val)
                ]
            )
        )
        for t in temps
    }
    best = min(tune, key=tune.get)
    print(tune, flush=True)
    rows = []
    for n in [6, 9, 12]:
        for mouse in [11, 12]:
            for k, (g, y, row) in enumerate(get(mouse, n, 48, mouse * 100 + n)):
                seed = mouse * 10000 + 100 * n + k
                size, i, j, _, x = g
                old = np.stack(
                    [
                        successors(p)
                        for p in gibbs(size, i, j, x[:, -1].numpy() + 2, seed, 64)
                    ]
                )
                r = dict(
                    n=n,
                    mouse=mouse,
                    k=k,
                    restricted_tracks=int((y == size).sum()),
                    Gibbs=assess(old, y, row),
                )
                for tag, t in [("Raw", 1.0), ("Transport", best)]:
                    links = generate(model, g, seed, t)
                    r[tag] = assess(links, y, row)
                rows.append(r)
        for tag in ["Gibbs", "Raw", "Transport"]:
            print(
                n,
                tag,
                {
                    key: round(float(np.mean([v[tag][key] for v in rows[-96:]])), 5)
                    for key in rows[-1][tag]
                },
                flush=True,
            )
    (OUT / "merge_transport.json").write_text(
        json.dumps(dict(validation=tune, temperature=best, rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["brier", "disagreement", "idf"],
        ["Successor Brier score", "Pairwise disagreement", "Mean sample IDF1"],
    ):
        for j, (tag, c) in enumerate(
            zip(["Gibbs", "Raw", "Transport"], ["#748bae", "#bf793e", "#007964"])
        ):
            a.bar(
                np.arange(3) + 0.26 * (j - 1),
                [
                    np.mean([r[tag][key] for r in rows if r["n"] == n])
                    for n in [6, 9, 12]
                ],
                0.26,
                color=c,
                label=tag,
            )
        a.set(
            xticks=range(3),
            xticklabels=[6, 9, 12],
            xlabel="Distinct bubbles",
            title=title,
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "merge_transport.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(folder / "iq10.npy")), 320, 630))
    evaluate(folder, detector, fit(folder, detector))
