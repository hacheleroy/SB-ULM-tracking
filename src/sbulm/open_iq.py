"""Framewise birth and death inference with a stochastic path cover of IQ peaks."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from .blind_iq import phase_series, track, render, OUT
from .overlap_posterior import GRID

T = 48


def movies(pool, b, seed, n=9):
    g = np.random.default_rng(seed)
    tt = np.arange(T)[None, :, None]
    start = g.integers(-9, 33, (b, 1, n))
    duration = g.integers(13, 30, (b, 1, n))
    alive = (tt >= start) & (tt < start + duration)
    t = (tt - start) / duration
    # Moving endpoints and impact parameter give unscheduled near encounters.
    theta = g.uniform(0, 2 * np.pi, (b, 1, n))
    u = (t - 0.5) * g.uniform(7, 11, (b, 1, n))
    v = g.uniform(-2.8, 2.8, (b, 1, n)) + g.uniform(-1.3, 1.3, (b, 1, n)) * np.sin(
        t * np.pi
    )
    x = torch.Tensor(
        np.stack(
            [
                u * np.cos(theta) - v * np.sin(theta),
                u * np.sin(theta) + v * np.cos(theta),
            ],
            -1,
        )
    )
    phi = phase_series(pool, T, b * n, g).T.reshape(b, n, T).transpose(0, 2, 1)
    z = torch.tensor(
        alive * g.uniform(0.8, 1.2, (b, 1, n)) * np.exp(1j * phi), dtype=torch.cfloat
    )
    y = torch.cat(
        [
            render(a, d, torch.tensor([1.32, 0.86]))
            for a, d in zip(x.split(12), z.split(12))
        ]
    )
    y += 0.16 * torch.view_as_complex(torch.Tensor(g.normal(size=(*y.shape, 2))))
    return y, x, torch.tensor(alive)


def frames(y):
    # All times, fixed sliding window. No event annotations.
    return (
        F.pad(y.abs(), (0, 0, 0, 0, 2, 2))
        .unfold(1, 5, 1)
        .permute(0, 1, 4, 2, 3)
        .flatten(0, 1)
    )


def heatmap(x, alive):
    return torch.cat(
        [
            (
                (-(GRID - a[..., None, None, :]).square().sum(-1) / 0.8).exp()
                * v[..., None, None]
            ).amax(2)
            for a, v in zip(x.split(10), alive.split(10))
        ]
    ).flatten(0, 1)


def train_detector(data):
    torch.manual_seed(630)
    y, x, alive = data
    img, label = frames(y), heatmap(x, alive)
    net = nn.Sequential(
        nn.Conv2d(5, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for k in range(650):
        j = torch.randint(len(img), (64,))
        pred = net(img[j])[:, 0]
        loss = ((pred - label[j]).square() * (1 + 4 * label[j])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k % 200 == 0:
            print(k, loss.item(), flush=True)
    return net.eval()


@torch.no_grad()
def detect(net, y):
    h = torch.cat([net(a)[:, 0] for a in frames(y).split(128)])
    top = (h == F.max_pool2d(h, 3, 1, 1)) & (h > 0.32)
    result = []
    for score, pk, img in zip(h.view_as(y.real), top.view_as(y.real), y):
        t, i, j = torch.where(pk)
        local = F.unfold(score[:, None], 3, padding=1)[t, :, i * 16 + j].clamp_min(0)
        offsets = (
            torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))
            .float()
            .flip(1)
        )
        p = torch.stack([j, i], 1) - 7.5 + local @ offsets / local.sum(1, keepdim=True)
        a = img[t, i, j]
        result.append((t.numpy(), p.numpy(), a.numpy(), score[t, i, j].numpy()))
    return result


def annotate(det, x, alive):
    t, p, _, _ = det
    ids = np.full(len(p), -1)
    for k in range(T):
        a, b = np.where(t == k)[0], np.where(alive[k])[0]
        d = cdist(p[a], x[k, b])
        i, j = linear_sum_assignment(np.minimum(d, 1.51))
        valid = d[i, j] <= 1.5
        ids[a[i[valid]]] = b[j[valid]]
    return ids


def edges(det, phase=True):
    t, p, z, h = det
    dt = t[None, :] - t[:, None]
    d = cdist(p, p)
    i, j = np.where((dt > 0) & (dt <= 5) & (d < 1.6 + dt))
    gap = dt[i, j]
    r = z[i].conj() * z[j]
    r = r / np.maximum(abs(r), 1.0e-6)
    f = np.column_stack(
        [
            d[i, j],
            gap,
            d[i, j] / gap,
            h[i],
            h[j],
            abs(z[i]),
            abs(z[j]),
            abs(abs(z[i]) - abs(z[j])),
            r.real,
            r.imag,
        ]
    )
    return i, j, torch.Tensor(f if phase else f[:, :8])


def train_links(dets, labels, phase):
    xx, yy = [], []
    for det, ids in zip(dets, labels):
        i, j, x = edges(det, phase)
        dest = np.full(len(ids), -1)
        for k in np.unique(ids[ids >= 0]):
            a = np.where(ids == k)[0]
            dest[a[:-1]] = a[1:]
        xx.append(x)
        yy.append(torch.Tensor((dest[i] == j).astype(float)))
    x, y = torch.cat(xx), torch.cat(yy)
    torch.manual_seed(631)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(900):
        k = torch.randint(len(x), (1024,))
        loss = F.binary_cross_entropy_with_logits(net(x[k]).flatten(), y[k])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def cover(size, i, j, logits):
    # Every detection can choose a later successor or terminate. Columns with
    # no incoming link are births. Positive time increments exclude cycles.
    c = np.full((size, 2 * size), 1.0e5)
    c[i, j] = -logits
    c[np.arange(size), size + np.arange(size)] = 0
    a, b = linear_sum_assignment(c)
    path = np.arange(size)
    for u, v in zip(a, b):
        if v < size:
            path[v] = path[u]
    return path


@torch.no_grad()
def bridge(net, det, phase, draws=0, seed=0, bonus=0.0):
    i, j, x = edges(det, phase)
    logits = net(x).flatten().numpy() + bonus
    if not draws:
        return cover(len(det[0]), i, j, logits)
    g = np.random.default_rng(seed)
    return [
        cover(len(det[0]), i, j, logits + 0.35 * g.logistic(size=len(i)))
        for _ in range(draws)
    ]


def metrics(det, ids, path, alive):
    t = det[0]
    valid = ids >= 0
    _, group = np.unique(path, return_inverse=True)
    total = alive.sum()
    counts = np.zeros((len(np.unique(path)), alive.shape[1]), int)
    np.add.at(counts, (group[valid], ids[valid]), 1)
    a, b = linear_sum_assignment(-counts)
    idf = 2 * counts[a, b].sum() / (total + len(ids))
    times = np.arange(T)
    events = []
    for start in [True, False]:
        truth = alive.argmax(0) if start else T - 1 - alive[::-1].argmax(0)
        pred = np.full(len(counts), T if start else -1)
        (np.minimum if start else np.maximum).at(pred, group, t)
        take = lambda x: x > 0 if start else x < T - 1
        hit = (
            (counts[a, b] > 0)
            & (abs(pred[a] - truth[b]) <= 1)
            & take(pred[a])
            & take(truth[b])
        )
        events.append(2 * hit.sum() / max(1, take(pred).sum() + take(truth).sum()))
    links = np.zeros((T, alive.shape[1]), int) - 1
    links[t[valid], ids[valid]] = group[valid]
    endpoints = []
    for i in range(alive.shape[1]):
        k = times[alive[:, i]]
        endpoints.append(links[k[0], i] >= 0 and links[k[0], i] == links[k[-1], i])
    return dict(
        idf=float(idf),
        birth=float(events[0]),
        death=float(events[1]),
        endpoint=float(np.mean(endpoints)),
        count_error=float(abs(np.bincount(t, minlength=T) - alive.sum(1)).mean()),
        detection=float(2 * valid.sum() / (total + len(ids))),
        tracks=len(counts),
    )


def calibrate(pool, detector, nets):
    # Adjust the cost of starting another track on disjoint validation movies.
    y, x, alive = movies(pool, 48, 635)
    dets = detect(detector, y)
    ids = [annotate(d, p, a) for d, p, a in zip(dets, x.numpy(), alive.numpy())]
    bonuses = []
    for phase, net in enumerate(nets):
        candidates = [0.0, 1.0, 2.0, 3.0, 4.0]
        scores = [
            np.mean(
                [
                    metrics(d, i, bridge(net, d, phase, bonus=b), v)["idf"]
                    for d, i, v in zip(dets, ids, alive.numpy())
                ]
            )
            for b in candidates
        ]
        bonuses.append(candidates[np.argmax(scores)])
        print(phase, scores, bonuses[-1])
    return bonuses


def evaluate(folder, detector, nets):
    bonus = calibrate(track(np.load(folder / "iq10.npy")), detector, nets)
    rows = []
    for mouse in (11, 12):
        pool = track(np.load(folder / f"iq{mouse}.npy"))
        for n in (6, 9, 12):
            y, x, v = movies(pool, 48, mouse * 100 + n, n)
            for k, (d, pos, alive) in enumerate(
                zip(detect(detector, y), x.numpy(), v.numpy())
            ):
                ids = annotate(d, pos, alive)
                r = dict(mouse=mouse, n=n, peak=int(alive.sum(1).max()))
                for tag, net, ph in [
                    ("Envelope", nets[0], False),
                    ("IQ", nets[1], True),
                ]:
                    path = bridge(net, d, ph, bonus=bonus[int(ph)])
                    r[tag] = metrics(d, ids, path, alive)
                r["bonus"] = bonus
                r["Unadjusted"] = metrics(d, ids, bridge(nets[1], d, True), alive)
                paths = bridge(nets[1], d, True, 8, k + mouse * 100, bonus[1])
                r["draw_idf"] = float(
                    np.mean([metrics(d, ids, path, alive)["idf"] for path in paths])
                )
                rows.append(r)
    (OUT / "open_iq.json").write_text(json.dumps(rows, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, n in enumerate([6, 9, 12]):
        group = [r for r in rows if r["n"] == n]
        print(
            n,
            "peak",
            np.mean([r["peak"] for r in group]),
            "draw",
            np.mean([r["draw_idf"] for r in group]),
        )
        for z, tag in enumerate(["Envelope", "IQ"]):
            stats = {
                k: float(np.mean([r[tag][k] for r in group])) for k in group[0][tag]
            }
            print(n, tag, stats)
            ax[0].bar(
                j + 0.36 * (z - 0.5),
                stats["idf"],
                0.35,
                color=["#8997b0", "#007964"][z],
                label=tag if j == 0 else None,
            )
        for a, pairs in zip(ax[1:], [["birth", "death"], ["detection", "endpoint"]]):
            for z, k in enumerate(pairs):
                a.bar(
                    j + 0.36 * (z - 0.5),
                    stats[k],
                    0.35,
                    color=["#4482a4", "#b56837"][z],
                    label=k.title() if j == 0 else None,
                )
    for a, title in zip(
        ax, ["Global IDF1", "IQ · event F1", "IQ · detection F1 and endpoint link rate"]
    ):
        a.set(
            xticks=range(3),
            xticklabels=["6", "9", "12"],
            xlabel="Distinct bubbles in 48 frames",
            ylim=(0, 1.05),
        )
        a.set_title(title, fontsize=11)
        a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.4), ncol=2)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "open_iq.png", dpi=150)


def run(folder):
    torch.set_num_threads(1)
    data = movies(track(np.load(folder / "iq10.npy")), 320, 630)
    detector = train_detector(data)
    dets = detect(detector, data[0])
    labels = [
        annotate(d, x, v) for d, x, v in zip(dets, data[1].numpy(), data[2].numpy())
    ]
    nets = [train_links(dets, labels, p) for p in (False, True)]
    evaluate(folder, detector, nets)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
