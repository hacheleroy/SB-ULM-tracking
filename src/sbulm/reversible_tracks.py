"""Reversible splits, merges and tail exchanges for variable-size path covers."""

import sys, json, time, random, math, bisect
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import torch
from torch import nn
from .merge_transport import encode, OUT, train_detector, track, movies, prepare, fit


def matrix(g):
    n, i, j, _, x = g
    z = np.full((n, n + 1), -np.inf)
    z[i.numpy(), j.numpy()] = x[:, -1].double().numpy() + 2
    z[:, n] = 0
    return z


def mode(z):
    n = len(z)
    a = np.concatenate([z[:, :n], np.zeros((n, n))], 1)
    return np.minimum(linear_sum_assignment(-a)[1], n)


def pairs(z):
    # Shortlist competitors for each of the top four non-stop destinations.
    n = len(z)
    k = min(4, n)
    idx = np.argpartition(-z[:, :n], k - 1, axis=1)[:, :k]
    p = np.zeros_like(z)
    p[np.arange(n)[:, None], idx] = 1
    p *= np.exp(z - z.max(1, keepdims=True))
    p[:, -1] = np.exp(-z.max(1))
    p /= p.sum(1, keepdims=True)
    u, d = np.nonzero(p[:, :n])
    bucket = [[] for _ in range(n)]
    for i, j in zip(u, d):
        bucket[j].append(int(i))
    pool = sorted({(a, b) for group in bucket for a in group for b in group if a < b})
    if not pool:
        return pool, np.empty((0, 8))
    a, b = np.array(pool).T
    # Symmetric pair features independent of the current sampled assignment.
    pa, pb = p[a, :n], p[b, :n]
    overlap = np.minimum(pa, pb)
    peak = np.stack([pa.max(1), pb.max(1)])
    stop = np.stack([p[a, n], p[b, n]])
    return pool, np.stack(
        [
            overlap.sum(1),
            overlap.max(1),
            (pa * pb).sum(1),
            (overlap > 0).sum(1) / 4,
            peak.min(0),
            peak.max(0),
            stop.min(0),
            stop.max(0),
        ],
        1,
    )


def acceptance(z, s, a, b):
    x, y = s[a], s[b]
    if x == y:
        return 0.0
    return math.exp(min(z[a][y] + z[b][x] - z[a][x] - z[b][y], 0.0))


def single(options, s, used, a, rng):
    x = s[a]
    n = len(s)
    if x < n:
        used[x] = False
    free = [(v, w) for v, w in options[a] if not used[v]]
    t = rng.random() * (1 + sum(w for _, w in free))
    s[a] = n
    for v, w in free:
        t -= w
        if t < 0:
            s[a] = v
            used[v] = True
            break
    return int(x == n) - int(s[a] == n)


def init(z, start):
    n = len(z)
    s = start.tolist()
    used = [False] * n
    for v in s:
        if v < n:
            used[v] = True
    table = z.tolist()
    edges = [
        [(v, math.exp(row[v])) for v in range(n) if row[v] > -math.inf] for row in table
    ]
    return s, used, table, edges


def policy():
    return nn.Sequential(
        nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
    )


def learn(graphs):
    features, targets = [], []
    rng = random.Random(660)
    for g in graphs:
        z = matrix(g)
        pool, x = pairs(z)
        s, used, table, edges = init(z, mode(z))
        labels = np.zeros(len(pool))
        for _ in range(8):
            for _ in range(2 * len(s)):
                single(edges, s, used, rng.randrange(len(s)), rng)
            labels += [acceptance(table, s, a, b) for a, b in pool]
        features.append(x)
        targets.append(labels / 8)
    x = torch.Tensor(np.vstack(features))
    y = torch.Tensor(np.concatenate(targets))
    torch.manual_seed(660)
    net = policy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(800):
        k = torch.randint(len(y), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[k]).flatten(), y[k])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def run_chain(z, initial, net, arm, seed, budget=None, blocks=0):
    # Shared preprocessing (scores, MAP and neighbor lists) precedes timing.
    s, used, table, edges = init(z, initial)
    n = len(s)
    rng = random.Random(seed)
    hist = np.zeros_like(z)
    rows = np.arange(n)
    count = 0
    events = [0, 0, 0, 0]
    clock = time.process_time_ns
    t0 = clock()
    pool = []
    if arm != "Single":
        pool, x = pairs(z)
        if pool and arm == "Learned":
            prob = net(torch.Tensor(x)).flatten().sigmoid().numpy().astype(float)
            weights = np.cumsum(0.9 * prob / prob.sum() + 0.1 / len(pool)).tolist()
    setup = (clock() - t0) / 1e6
    elapsed = setup
    while count < blocks if budget is None else elapsed < budget:
        for _ in range(32):
            if pool and rng.random() < 0.5:
                events[3] += 1
                if arm == "Learned":
                    a, b = pool[
                        min(bisect.bisect(weights, rng.random()), len(pool) - 1)
                    ]
                else:
                    a, b = rng.choice(pool)
                if rng.random() < acceptance(table, s, a, b):
                    events[2] += 1
                    s[a], s[b] = s[b], s[a]
            else:
                change = single(edges, s, used, rng.randrange(n), rng)
                if change:
                    events[int(change < 0)] += 1
        if budget is not None or count >= blocks // 4:
            hist[rows, s] += 1
        count += 1
        elapsed = (clock() - t0) / 1e6
    if not hist.sum():
        raise RuntimeError("increase budget to cover setup")
    return hist / hist.sum(1, keepdims=True), dict(
        cpu_ms=elapsed,
        setup_ms=setup,
        steps=count * 32,
        merges=events[0],
        splits=events[1],
        exchanges=events[2],
        proposals=events[3],
    )


def distance(p, q):
    return float(np.mean(((p - q) ** 2).sum(1)))


def brier(p, y):
    return float(np.mean(1 + (p**2).sum(1) - 2 * p[np.arange(len(y)), y]))


def evaluate(root, detector, event):
    def get(mouse, n, b, seed):
        return [encode(event, r) for r in prepare(detector, root, mouse, n, b, seed)]

    net = learn([r[0] for r in get(10, 9, 128, 630)])
    rows = []
    arms = ["Single", "Uniform", "Learned"]
    for n in [6, 9, 12]:
        for mouse in [11, 12]:
            for k, (g, y, _) in enumerate(get(mouse, n, 8, 66000 + mouse * 100 + n)):
                seed = mouse * 10000 + n * 100 + k
                z = matrix(g)
                start = mode(z)
                refs = [
                    run_chain(z, s, net, arm, seed + 100 + j, blocks=6400)[0]
                    for j, (s, arm) in enumerate(
                        [(start, "Uniform"), (np.full(len(z), len(z)), "Learned")]
                    )
                ]
                ref = np.mean(refs, 0)
                data = dict(
                    n=n,
                    mouse=mouse,
                    k=k,
                    ref_gap=distance(*refs),
                    ref_brier=brier(ref, y.numpy()),
                )
                for j in range(3):
                    for tag in np.roll(arms, j + k):
                        p, counts = run_chain(z, start, net, tag, seed + 10 * j, 30.0)
                        data.setdefault(str(tag), []).append(
                            dict(
                                error=distance(p, ref),
                                brier=brier(p, y.numpy()),
                                **counts
                            )
                        )
                rows.append(data)
        group = rows[-16:]
        print(
            n,
            "ref",
            np.mean([r["ref_gap"] for r in group]),
            np.mean([r["ref_brier"] for r in group]),
            flush=True,
        )
        for tag in arms:
            print(
                tag,
                {
                    key: round(
                        float(np.mean([d[key] for r in group for d in r[tag]])), 6
                    )
                    for key in group[0][tag][0]
                },
                flush=True,
            )
    (OUT / "reversible_tracks.json").write_text(json.dumps(rows, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["error", "brier", "exchanges"],
        ["Squared marginal error", "Successor Brier score", "Accepted exchanges"],
    ):
        for j, (tag, c) in enumerate(zip(arms, ["#758baa", "#bd7739", "#007964"])):
            vals = [
                np.mean([d[key] for r in rows if r["n"] == n for d in r[tag]])
                for n in [6, 9, 12]
            ]
            a.bar(np.arange(3) + 0.26 * (j - 1), vals, 0.26, label=tag, color=c)
        a.set(
            xticks=range(3),
            xticklabels=[6, 9, 12],
            title=title,
            xlabel="Distinct bubbles",
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(OUT / "reversible_tracks.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(root, detector, fit(root, detector))
