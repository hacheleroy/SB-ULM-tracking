"""Reversible exchange of internal track segments under a measured CPU budget."""

import bisect, json, random, math, sys, time, gc
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from .reversible_tracks import (
    encode,
    prepare,
    train_detector,
    track,
    movies,
    fit,
    OUT,
    matrix,
    mode,
    learn,
    pairs,
    init,
    single,
    acceptance,
    run_chain,
    distance,
    brier,
)


def teachers(root, detector, event):
    def get(mouse, n, b, seed):
        return [encode(event, r) for r in prepare(detector, root, mouse, n, b, seed)]

    net = learn([r[0] for r in get(10, 9, 128, 630)])
    rows = []
    for mouse in (10, 11, 12):
        for n in (6, 9, 12):
            for k, (g, y, _) in enumerate(
                get(mouse, n, 4 if mouse == 10 else 8, 67000 + 100 * mouse + n)
            ):
                z = matrix(g)
                start = mode(z)
                seed = mouse * 10000 + n * 100 + k
                refs = [
                    run_chain(z, s, net, arm, seed + 100 + j, blocks=6400)[0]
                    for j, (s, arm) in enumerate(
                        [(start, "Uniform"), (np.full(len(z), len(z)), "Learned")]
                    )
                ]
                rows.append(
                    (
                        mouse,
                        n,
                        k,
                        z,
                        start,
                        seed,
                        y.numpy(),
                        np.mean(refs, 0),
                        distance(*refs),
                    )
                )
            print("reference", mouse, n, flush=True)
    return net, rows


def segment(s, a, b, length):
    """Trace two disjoint strings. The same starts trace the exchanged strings in reverse moves."""
    u, v = a, b
    stop = len(s)
    seen = {a, b}
    for _ in range(length):
        u, v = s[u], s[v]
        if u == stop or v == stop or u in seen or v in seen or u == v:
            return None
        seen.update((u, v))
    if s[u] == s[v]:
        return None
    return u, v


def exchange(z, s, a, b, length, rng):
    ends = segment(s, a, b, length)
    if ends is None:
        return False
    u, v = ends
    x, y, r, t = s[a], s[b], s[u], s[v]
    delta = (
        z[a][y] + z[b][x] - z[a][x] - z[b][y] + z[u][t] + z[v][r] - z[u][r] - z[v][t]
    )
    if rng.random() >= math.exp(min(delta, 0.0)):
        return False
    s[a], s[b], s[u], s[v] = y, x, t, r
    return True


def sweep(z, s, backbone, a, b, length, rng):
    # The paths are frozen at MAP, independent of the current sampled links.
    # Reverse scan is the adjoint of the forward product of MH kernels.
    pairs_ = []
    for _ in range(length):
        if a == len(s) or b == len(s):
            break
        pairs_.append((a, b))
        a, b = backbone[a], backbone[b]
    if rng.random() < 0.5:
        pairs_.reverse()
    changed = 0
    for u, v in pairs_:
        if rng.random() < acceptance(z, s, u, v):
            s[u], s[v] = s[v], s[u]
            changed += 1
    return changed


@torch.no_grad()
def sample(z, start, net, seed, policy, budget=30.0):
    pair_rate, power, internal, length = policy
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
    backbone = start.tolist()
    multi = swaps = trials = hits = steps = 0
    elapsed = setup
    while elapsed < budget:
        for _ in range(32):
            if pool and rng.random() < pair_rate:
                a, b = pool[min(bisect.bisect(weights, rng.random()), len(pool) - 1)]
                if internal and rng.random() < internal:
                    trials += 1
                    if length > 0:
                        moved = exchange(table, s, a, b, length, rng) * 2
                    else:
                        moved = sweep(table, s, backbone, a, b, -length, rng)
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
        multiple=multi,
        tails=swaps,
    )


def score(net, row, policy, repeat):
    mouse, n, k, z, start, seed, y, ref, gap = row
    p, d = sample(z, start, net, seed + 10 * repeat, policy)
    return dict(**d, error=distance(p, ref), brier=brier(p, y))


def evaluate(net, rows):
    # Disable cyclic GC identically in all timed arms. Charge proposal construction.
    net(torch.zeros((16, 8)))  # warm up shared inference kernels
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        train = [r for r in rows if r[0] == 10]
        test = [r for r in rows if r[0] != 10]
        policies = [
            (rate, power, frac, length)
            for rate in (0.15, 0.45)
            for power in (0.55, 1.0)
            for frac in (0.2, 0.6)
            for length in (2, 4, -2, -4)
        ]
        train_errors = np.zeros((len(policies), len(train), 2))
        rng = np.random.default_rng(670)
        for i, row in enumerate(train):
            for rep in range(2):
                for j in rng.permutation(len(policies)):
                    train_errors[j, i, rep] = score(net, row, policies[j], rep)["error"]
        loss = train_errors.mean((1, 2))

        def pick(sign):
            return policies[
                min(
                    [j for j, p in enumerate(policies) if p[3] * sign > 0],
                    key=loss.__getitem__,
                )
            ]

        cut = pick(1)
        best = pick(-1)
        print("policy", best, train_errors.mean((1, 2)), flush=True)
        arms = {
            "Previous": (0.5, 1.0, 0.0, 0),
            "Tuned tails": (*best[:2], 0.0, 0),
            "Double cut": cut,
            "Sweep": best,
        }
        data = []
        for row in test:
            mouse, n, k, *_, gap = row
            record = {tag: [] for tag in arms}
            for repeat in range(5):
                for tag in rng.permutation(list(arms)):
                    record[tag].append(score(net, row, arms[tag], repeat))
            data.append(dict(mouse=mouse, n=n, k=k, gap=gap, **record))
    finally:
        if enabled:
            gc.enable()
    (OUT / "interval_moves.json").write_text(
        json.dumps(
            dict(policies=policies, loss=train_errors.tolist(), arms=arms, test=data),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(arms, ["#748baa", "#bb7538", "#aa87b2", "#007964"])
    ):

        def avg(key, n=None):
            return np.mean(
                [x[key] for r in data if n is None or r["n"] == n for x in r[tag]]
            )

        print(tag, {k: round(avg(k), 7) for k in data[0][tag][0]}, flush=True)
        for a, k, title in zip(
            ax,
            ["error", "brier", "steps"],
            ["Squared marginal error", "Successor Brier score", "Proposals per 30 ms"],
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
    fig.savefig(OUT / "interval_moves.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(*teachers(root, detector, fit(root, detector)))
