"""Learn an endpoint-conditioned law for paired paths, corrected by MH."""

import bisect, json, random, math, sys, time, gc
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
import torch
from .interval_moves import (
    teachers,
    train_detector,
    track,
    movies,
    fit,
    OUT,
    pairs,
    init,
    single,
    acceptance,
    exchange,
    distance,
    brier,
)

# Parity of swaps preserves both final identities.
MASKS = [
    tuple(i for i in range(4) if j >> i & 1)
    for j in range(1, 16)
    if j.bit_count() % 2 == 0
]


def routes(z, s, a, b):
    links = []
    gains = []
    seen = {a, b}
    for _ in range(4):
        u, v = s[a], s[b]
        if u == len(s) or v == len(s) or u in seen or v in seen or u == v:
            return None
        seen.update((u, v))
        links.append((a, b))
        gains.append(z[a][v] + z[b][u] - z[a][u] - z[b][v])
        a, b = u, v
    if sum(math.isfinite(x) for x in gains) < 2:
        return None
    options = [m for m in MASKS if all(math.isfinite(gains[i]) for i in m)]
    return links, gains, options


def learn_law(rows):
    # Conditional log loss of pilot covers, including the no-change alternative.
    rng = random.Random(680)
    data = []
    for mouse, _, _, z, start, *_ in rows:
        if mouse != 10:
            continue
        s, used, table, edges = init(z, start)
        pool = pairs(z)[0]
        for j in range(36):
            for _ in range(len(s) * 3):
                if rng.random() < 0.5:
                    a, b = rng.choice(pool)
                    if rng.random() < acceptance(table, s, a, b):
                        s[a], s[b] = s[b], s[a]
                else:
                    single(edges, s, used, rng.randrange(len(s)), rng)
            if j < 8:
                continue
            for a, b in pool:
                route = routes(table, s, a, b)
                if route:
                    _, gains, options = route
                    f = np.zeros((8, 4))
                    for k, m in enumerate(options):
                        for i in m:
                            f[k + 1, i] = gains[i]
                    data.append((f, len(options)))
    x = np.stack([a for a, _ in data])
    valid = np.arange(8) <= np.array([n for _, n in data])[:, None]

    def objective(w):
        logits = np.where(valid, x @ w, -np.inf)
        p = softmax(logits, 1)
        return (
            logsumexp(logits, axis=1).mean() + 0.001 * w @ w,
            (x * p[:, :, None]).sum(1).mean(0) + 0.002 * w,
        )

    opt = minimize(
        objective, np.zeros(4), jac=True, method="L-BFGS-B", bounds=[(0, 2)] * 4
    )
    assert opt.success
    return opt.x.tolist(), len(x)


def law(gains, options, w):
    logs = [sum(gains[i] * w[i] for i in m) for m in options]

    # Forward excludes the current path. Reverse excludes the proposed one.
    def lse(vals):
        x = max(vals)
        return x + math.log(sum(math.exp(v - x) for v in vals))

    norm = lse(logs)
    prob = [math.exp(x - norm) for x in logs]
    alpha = [
        math.exp(
            min(
                0.0,
                sum(gains[i] for i in m)
                + norm
                - logs[k]
                - lse([0.0] + logs[:k] + logs[k + 1 :]),
            )
        )
        for k, m in enumerate(options)
    ]
    return prob, alpha


def bridge(z, s, a, b, w, rng):
    entry = routes(z, s, a, b)
    if entry is None:
        return 0, 0
    links, gains, options = entry
    prob, alpha = law(gains, options, w)
    j = rng.choices(range(len(options)), weights=prob)[0]
    if rng.random() >= alpha[j]:
        return len(options), 0
    for i in options[j]:
        u, v = links[i]
        s[u], s[v] = s[v], s[u]
    return len(options), len(options[j])


@torch.no_grad()
def sample(z, start, net, seed, policy, budget=30.0):
    pair_rate, power, internal, kind, w = policy
    s, used, table, edges = init(z, start)
    rng = random.Random(seed)
    hist = np.zeros_like(z)
    rows = np.arange(len(s))
    clock = time.process_time_ns
    tick = clock()
    pool, x = pairs(z)
    if pool:
        prob = net(torch.Tensor(x)).flatten().sigmoid().numpy().astype(float) ** power
        weights = np.cumsum(0.9 * prob / prob.sum() + 0.1 / len(pool)).tolist()
    setup = (clock() - tick) / 1e6
    eligible = rich = 0
    multi = swaps = trials = hits = steps = 0
    elapsed = setup
    while elapsed < budget:
        for _ in range(32):
            if pool and rng.random() < pair_rate:
                a, b = pool[min(bisect.bisect(weights, rng.random()), len(pool) - 1)]
                if internal and rng.random() < internal:
                    trials += 1
                    if kind == "Cut":
                        moved = exchange(table, s, a, b, 3, rng) * 2
                    else:
                        m, moved = bridge(table, s, a, b, w, rng)
                        eligible += int(m > 0)
                        rich += int(m > 1)
                    hits += int(moved > 0)
                    multi += int(moved > 1)
                elif rng.random() < acceptance(table, s, a, b):
                    s[a], s[b] = s[b], s[a]
                    swaps += 1
            else:
                single(edges, s, used, rng.randrange(len(s)), rng)
        hist[rows, s] += 1
        steps += 32
        elapsed = (clock() - tick) / 1e6
    if not steps:
        hist[rows, start] = 1
    return hist / max(1, steps // 32), dict(
        ms=elapsed,
        setup=setup,
        steps=steps,
        trials=trials,
        segments=hits,
        eligible=eligible,
        rich=rich,
        tails=swaps,
    )


def score(net, row, policy, repeat):
    mouse, n, k, z, start, seed, y, ref, gap = row
    p, d = sample(z, start, net, seed + 10 * repeat, policy)
    return dict(**d, error=distance(p, ref), brier=brier(p, y))


def evaluate(net, rows):
    w, n = learn_law(rows)
    print("learned", w, n, flush=True)
    net(torch.zeros((16, 8)))
    rng = np.random.default_rng(681)
    arms = {
        k: (
            0.45,
            1.0,
            0.0 if k == "Tails" else 0.2,
            k,
            w if k == "Bridge" else [0.0] * 4,
        )
        for k in ["Tails", "Cut", "Uniform", "Bridge"]
    }
    data = []
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for row in rows:
            mouse, count, k, *_, gap = row
            if mouse == 10:
                continue
            record = {tag: [] for tag in arms}
            for repeat in range(4):
                for tag in rng.permutation(list(arms)):
                    record[tag].append(score(net, row, arms[tag], repeat + 8))
            data.append(dict(mouse=mouse, n=count, k=k, gap=gap, **record))
    finally:
        if enabled:
            gc.enable()
    (OUT / "endpoint_paths.json").write_text(
        json.dumps(dict(arms=arms, examples=n, test=data), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(arms, ["#748baa", "#bb7538", "#aa87b2", "#007964"])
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
            ["segments", "error", "brier"],
            [
                "Accepted blocks per run",
                "Squared marginal error",
                "Successor Brier score",
            ],
        ):
            a.bar(
                np.arange(3) + 0.21 * (j - 1.5),
                [avg(k, n) for n in (6, 9, 12)],
                0.21,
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
        ncol=4,
        frameon=False
    )
    fig.savefig(OUT / "endpoint_paths.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(*teachers(root, detector, fit(root, detector)))
