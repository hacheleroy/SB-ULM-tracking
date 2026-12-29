"""Birth, continuation and termination in a distribution over path covers."""

import json, sys, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .open_iq import (
    OUT,
    T,
    track,
    movies,
    train_detector,
    detect,
    annotate,
    edges,
    cover,
    metrics,
)


def graph(y, d, ids):
    t, p, _, h = d
    # Centred seven-frame envelope patch. Zero padding at movie boundaries.
    windows = (
        F.pad(y.abs(), (2, 2, 2, 2, 3, 3))
        .unfold(0, 7, 1)
        .unfold(1, 5, 1)
        .unfold(2, 5, 1)
    )
    xy = np.rint(p + 7.5).astype(int).clip(0, 15)
    patch = windows[t, xy[:, 1], xy[:, 0]].reshape(len(t), 175)
    aux = torch.Tensor(np.column_stack([p / 5, h, t / 47, p + 7.5 - xy]))
    i, j, x = edges(d)
    f = torch.cat([x, torch.Tensor(p[j] - p[i])], 1)
    dest = np.full(len(t), -1)
    for k in np.unique(ids[ids >= 0]):
        a = np.where(ids == k)[0]
        dest[a[:-1]] = a[1:]
    return (
        torch.cat([patch, aux], 1),
        torch.tensor(i),
        torch.tensor(j),
        f,
        torch.tensor(dest[i] == j),
    )


def batch(graphs):
    offset = 0
    data = []
    for a, i, j, f, y in graphs:
        data.append((a, i + offset, j + offset, f, y))
        offset += len(a)
    return tuple(map(torch.cat, zip(*data)))


class Life(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(181, 64), nn.SiLU(), nn.Linear(64, 24), nn.SiLU()
        )
        self.event = nn.Linear(24, 2)
        self.pair = nn.Sequential(
            nn.Linear(60, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def forward(self, a, i, j, f):
        h = self.encode(a)
        birth, death = self.event(h).T
        links = self.pair(torch.cat([h[i], h[j], f], 1)).flatten()
        return links - death[i] - birth[j], birth, death


def objective(model, g):
    a, i, j, f, y = g
    z, b, d = model(a, i, j, f)

    # Competing outgoing and incoming links, each with a no-link option.
    def local(q, event):
        s = torch.ones_like(event).index_add(0, q, z.clamp(-30, 30).exp())
        none = torch.ones_like(event)
        none[q[y]] = 0
        return (
            s.log().mean()
            - z.clamp(-30, 30)[y].sum() / len(a)
            + 0.5 * F.binary_cross_entropy_with_logits(event, none)
        )

    return local(i, d) + local(j, b)


def prepare(detector, folder, mouse, n, size, seed):
    data = movies(track(np.load(folder / f"iq{mouse}.npy")), size, seed, n)
    dets = detect(detector, data[0])
    rows = []
    for d, frame, x, v in zip(dets, *data):
        ids = annotate(d, x.numpy(), v.numpy())
        rows.append((graph(frame, d, ids), d, ids, v.numpy()))
    return rows


def fit(folder, detector):
    data = prepare(detector, folder, 10, 9, 320, 630)
    torch.manual_seed(640)
    rng = np.random.default_rng(640)
    model = Life()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for k in range(1200):
        g = batch([data[i][0] for i in rng.integers(len(data), size=4)])
        loss = objective(model, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % 300 == 0:
            print(k, float(loss.detach()), flush=True)
    return model.eval()


def gibbs(n, i, j, score, seed, steps=24):
    """Single-source Gibbs updates with a free termination option of weight one."""
    rng = random.Random(seed)
    options = [[] for _ in range(n)]
    for u, v, w in zip(i.tolist(), j.tolist(), np.exp(score).tolist()):
        options[u].append((v, w))
    used = [False] * n
    dest = [-1] * n
    order = list(range(n))
    for k in range(steps):
        rng.shuffle(order)
        for u in order:
            if dest[u] >= 0:
                used[dest[u]] = False
            choices = [(v, w) for v, w in options[u] if not used[v]]
            r = rng.random() * (1 + sum(w for _, w in choices))
            dest[u] = -1
            for v, w in choices:
                r -= w
                if r < 0:
                    dest[u] = v
                    used[v] = True
                    break
        if k >= steps // 2 and k % 2:
            path = np.arange(n)
            for u, v in enumerate(dest):
                if v >= 0:
                    path[v] = path[u]
            yield path


@torch.no_grad()
def decode(model, row, bonus, seed=None):
    (a, i, j, f, _), det, ids, alive = row
    z, b, d = model(a, i, j, f)
    score = z.numpy() + bonus
    path = cover(len(a), i.numpy(), j.numpy(), score)
    result = metrics(det, ids, path, alive)
    if seed is not None:
        draws = [
            metrics(det, ids, path, alive) for path in gibbs(len(a), i, j, score, seed)
        ]
        result["sample_idf"] = float(np.mean([d["idf"] for d in draws]))
        result["sample_tracks"] = float(np.mean([d["tracks"] for d in draws]))
    return result


def evaluate(folder, detector, model):
    val = prepare(detector, folder, 10, 9, 48, 635)
    tune = {
        b: float(np.mean([decode(model, r, b)["idf"] for r in val]))
        for b in [-2, -1, 0, 1, 2, 3, 4, 5, 6]
    }
    bonus = max(tune, key=tune.get)
    print(tune, flush=True)
    prev = json.loads((OUT / "open_iq.json").read_text())
    rows = []
    for mouse in [11, 12]:
        for n in [6, 9, 12]:
            data = prepare(detector, folder, mouse, n, 48, mouse * 100 + n)
            old = [r for r in prev if r["mouse"] == mouse and r["n"] == n]
            for k, row in enumerate(data):
                base = old[k]["IQ"]
                pred = decode(model, row, bonus, mouse * 10000 + n * 100 + k)
                assert abs(pred["detection"] - base["detection"]) < 1e-8
                rows.append(
                    dict(
                        mouse=mouse,
                        n=n,
                        k=k,
                        baseline=base,
                        life=pred,
                        zero=decode(model, row, 0),
                    )
                )
            print(
                mouse,
                n,
                {
                    key: round(np.mean([r["life"][key] for r in rows[-48:]]), 4)
                    for key in pred
                },
                flush=True,
            )
    (OUT / "life_bridge.json").write_text(
        json.dumps(dict(validation=tune, bonus=bonus, rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    ns = [6, 9, 12]
    for a, key, title in zip(
        ax,
        ["idf", "endpoint", "tracks"],
        ["Global IDF1", "Endpoint link fraction", "Tracks per movie"],
    ):
        for j, (tag, name, c) in enumerate(
            zip(
                ["baseline", "life"],
                ["Pair classifier", "Joint events and links"],
                ["#748bae", "#007964"],
            )
        ):
            a.bar(
                np.arange(3) + 0.34 * (j - 0.5),
                [np.mean([r[tag][key] for r in rows if r["n"] == n]) for n in ns],
                0.34,
                color=c,
                label=name,
            )
        a.set(xticks=range(3), xticklabels=ns, xlabel="Distinct bubbles", title=title)
        a.spines[["top", "right"]].set_visible(False)
    ax[2].scatter(range(3), ns, marker="_", s=450, color="black", label="True count")
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "life_bridge.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(root, detector, fit(root, detector))
