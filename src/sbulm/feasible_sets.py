"""Learn where to build a locally balanced menu of feasible edits to a path cover."""

from pathlib import Path
import math, random, sys, json, time, gc, bisect
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .joint_paths import (
    init,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    OUT,
    distance,
    brier,
    timed,
    train_joint,
)


def features(z):
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    conflict = p.sum(0) - p
    conflict[:, -1] = 0
    q = np.sort(p, axis=1)
    return torch.Tensor(
        np.column_stack(
            [
                q[:, -1],
                q[:, -2],
                p[:, -1],
                1 - (p * p).sum(1),
                (p * conflict).sum(1),
                (p / (1 + conflict)).sum(1),
                z.max(1) / 10,
                np.isfinite(z).mean(1),
            ]
        )
    )


def learn(rows):
    x = torch.cat([features(r[3]) for r in rows])
    y = torch.Tensor(np.concatenate([1 - (r[7] ** 2).sum(1) for r in rows]))
    torch.manual_seed(701)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid()
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    for _ in range(400):
        loss = nn.functional.binary_cross_entropy(model(x).flatten(), y.clamp(0, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def menu(i, s, owner, z, edges, priority):
    # For fixed i, all free destinations, stop, and valid two-link swaps.
    x = s[i]
    n = len(s)
    out = []
    total = 0.0
    for y, _ in edges[i]:
        if x == y:
            continue
        j = -1 if y == n else owner[y]
        d = z[i][y] - z[i][x]
        if j >= 0:
            # Swapping a stop would have no unique reverse owner.
            if x == n or z[j][x] == -math.inf:
                continue
            d += z[j][x] - z[j][y]
        # Symmetric multiplier for partner j and a locally balanced function.
        total += (priority[j] if j >= 0 else 1.0) * math.exp(min(0.0, d))
        out.append((total, y, j))
    return out, total


def change(s, owner, i, y, j):
    n = len(s)
    x = s[i]
    s[i] = y
    if y < n:
        owner[y] = i
    if x < n:
        owner[x] = j
    if j >= 0:
        s[j] = x


def update(i, s, owner, z, edges, w, rng):
    a, Z = menu(i, s, owner, z, edges, w)
    if not Z:
        return 0, 0, 0
    u = rng.random() * Z
    _, y, j = next(m for m in a if m[0] >= u)
    x = s[i]
    change(s, owner, i, y, j)
    _, R = menu(i, s, owner, z, edges, w)
    if rng.random() * R < Z:
        return len(a), 1, int(j >= 0)
    change(s, owner, i, x, j)
    return len(a), 0, 0


@torch.no_grad()
def sample(z, start, policy, model, seed):
    rate, power, partner = policy
    s, used, table, edges = init(z, start)
    for edge in edges:
        edge.append((len(s), 1.0))
    rng = random.Random(seed)
    n = len(s)
    hist = np.zeros_like(z)
    idx = np.arange(n)
    tick = time.process_time_ns()
    owner = [-1] * n
    for i, x in enumerate(s):
        if x < n:
            owner[x] = i
    mass = (
        (0.015 + model(features(z)).flatten().numpy().astype(float)) ** power
        if power
        else np.ones(n)
    )
    cum = mass.cumsum().tolist()
    w = (mass / mass.mean()).clip(0.15, 6).tolist() if partner else [1.0] * n
    elapsed = (time.process_time_ns() - tick) * 1e-6
    count = trials = options = accepted = swaps = multiple = 0
    while elapsed < 30:
        for _ in range(32):
            i = min(bisect.bisect(cum, rng.random() * cum[-1]), n - 1)
            if rng.random() < rate:
                trials += 1
                m, a, b = update(i, s, owner, table, edges, w, rng)
                options += m
                multiple += int(m > 1)
                accepted += a
                swaps += b
            else:
                x = s[i]
                if x < n:
                    owner[x] = -1
                choices = [(v, p) for v, p in edges[i] if v == n or owner[v] < 0]
                u = rng.random() * sum(p for _, p in choices)
                for v, p in choices:
                    u -= p
                    if u <= 0:
                        break
                s[i] = v
                if v < n:
                    owner[v] = i
        count += 32
        hist[idx, s] += 1
        elapsed = (time.process_time_ns() - tick) * 1e-6
    if not count:
        hist[idx, start] = 1
    return hist / max(1, count // 32), dict(
        ms=elapsed,
        steps=count,
        attempts=trials,
        options=options,
        multiple=multiple,
        accepted=accepted,
        swaps=swaps,
    )


def evaluate(net, rows):
    train = [r for r in rows if r[0] == 10]
    test = [r for r in rows if r[0] != 10]
    model = learn(train)
    prior, _, _ = train_joint(rows, net)

    def score(row, pol, offset):
        _, _, _, z, start, seed, y, ref, _ = row
        if isinstance(pol, str):
            p, d = timed(z, start, net, seed + offset, pol, prior, None)
        else:
            p, d = sample(z, start, pol, model, seed + offset)
        return dict(**d, error=distance(p, ref), brier=brier(p, y))

    rng = np.random.default_rng(700)
    policies = [
        (r, p, b)
        for r in [0.1, 0.35, 0.7]
        for p in [0.5, 1.0, 1.5]
        for b in [False, True]
    ]
    loss = np.zeros((len(policies), len(train), 3))
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i, row in enumerate(train):
            for rep in range(3):
                for j in rng.permutation(len(policies)):
                    loss[j, i, rep] = score(row, policies[j], 400 + rep)["error"]
        best = policies[np.argmin(loss.mean((1, 2)))]
        print("policy", best, loss.mean((1, 2)), flush=True)
        arms = {
            "Tails": "Tails",
            "Bridge": "Joint",
            "Uniform": (best[0], 0, False),
            "Gibbs": (0, best[1], False),
            "Learned": best,
        }
        data = []
        for row in test:
            mouse, n, k, *_, gap = row
            record = {tag: [] for tag in arms}
            for repeat in range(5):
                for tag in rng.permutation(list(arms)):
                    record[tag].append(score(row, arms[tag], 500 + repeat))
            data.append(dict(mouse=mouse, n=n, k=k, gap=gap, **record))
    finally:
        if enabled:
            gc.enable()
    (OUT / "feasible_sets.json").write_text(
        json.dumps(
            dict(policies=policies, loss=loss.tolist(), arms=arms, test=data),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(arms, ["#748baa", "#bb7538", "#aa87b2", "#41475f", "#007964"])
    ):

        def avg(key, n=None):
            return float(
                np.mean(
                    [x[key] for r in data if n is None or r["n"] == n for x in r[tag]]
                )
            )

        print(tag, {k: round(avg(k), 8) for k in data[0][tag][0]}, flush=True)
        for a, k, title in zip(
            ax,
            ["error", "steps", "brier"],
            ["Squared marginal error", "Proposals per 30 ms", "Brier score"],
        ):
            a.bar(
                np.arange(3) + 0.16 * (j - 2),
                [avg(k, n) for n in (6, 9, 12)],
                0.16,
                label=tag,
                color=c,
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
        ncol=5,
        frameon=False
    )
    fig.savefig(OUT / "feasible_sets.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(*teachers(root, detector, fit(root, detector)))
