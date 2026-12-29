"""Tail exchanges with learned scan weights and conditional marginal estimates."""

from pathlib import Path
import bisect, gc, json, random, sys, time
import numpy as np
import matplotlib.pyplot as plt
import torch
from .feasible_sets import features, learn
from .joint_paths import (
    train_detector,
    movies,
    track,
    teachers,
    fit,
    OUT,
    init,
    pairs,
    acceptance,
    single,
    distance,
    brier,
)


def sparse(z):
    i, j = np.where(np.isfinite(z))
    return i, j, np.exp(z[i, j] - z.max(1)[i])


def conditional(edges, s):
    """For each detection integrate out its link given all other links."""
    i, j, w = edges
    n = len(s)
    free = np.ones(n + 1, bool)
    free[s] = False
    free[n] = True
    a = w * (free[j] | (s[i] == j))
    return a / np.bincount(i, a, minlength=n)[i]


@torch.no_grad()
def scans(net, model, z, power):
    mass = (
        (0.015 + model(features(z)).flatten().numpy().astype(float)) ** power
        if power
        else None
    )
    scan = mass.cumsum().tolist() if power else None
    pool, x = pairs(z)
    if not pool:
        return scan, [], []
    weights = net(torch.Tensor(x)).flatten().sigmoid().numpy().astype(float)
    if power:
        i, j = np.array(pool).T
        weights *= np.sqrt(mass[i] * mass[j])
    return (
        scan,
        pool,
        (0.9 * weights / weights.sum() + 0.1 / len(pool)).cumsum().tolist(),
    )


def sample(net, model, z, start, seed, power, stride, budget=30.0, fixed=None):
    s, used, table, edges = init(z, start)
    rng = random.Random(seed)
    n = len(s)
    idx = np.arange(n)
    hist = np.zeros_like(z)
    tick = time.process_time_ns()
    scan, pool, cum = scans(net, model, z, power)
    if stride:
        rb = sparse(z)
        total = np.zeros(len(rb[0]))
    blocks = hits = 0
    elapsed = (time.process_time_ns() - tick) * 1.0e-6
    while blocks * 32 < fixed if fixed is not None else elapsed < budget:
        for _ in range(stride or 1):
            for _ in range(32):
                if pool and rng.random() < 0.45:
                    a, b = pool[min(bisect.bisect(cum, rng.random()), len(pool) - 1)]
                    if rng.random() < acceptance(table, s, a, b):
                        s[a], s[b] = s[b], s[a]
                        hits += 1
                else:
                    i = (
                        rng.randrange(n)
                        if scan is None
                        else min(bisect.bisect(scan, rng.random() * scan[-1]), n - 1)
                    )
                    single(edges, s, used, i, rng)
            blocks += 1
        state = np.array(s)
        hist[idx, state] += 1
        if stride:
            total += conditional(rb, state)
        elapsed = (time.process_time_ns() - tick) * 1.0e-6
    if not blocks:
        hist[idx, start] = 1
    count = max(1, blocks // (stride or 1))
    raw = hist / count
    p = raw
    if blocks and stride:
        p = np.zeros_like(z)
        p[rb[0], rb[1]] = total / count
    return (
        p,
        raw,
        dict(
            ms=(time.process_time_ns() - tick) * 1.0e-6, steps=blocks * 32, swaps=hits
        ),
    )


def variance(stack):
    return float(np.var(stack, axis=0, ddof=1).sum(1).mean())


def evaluate(net, rows):
    train = [r for r in rows if r[0] == 10]
    test = [r for r in rows if r[0] != 10]
    model = learn(train)

    def run(row, pol, offset):
        _, _, _, z, start, seed, y, ref, _ = row
        p, raw, d = sample(net, model, z, start, seed + offset, *pol)
        return (
            p,
            raw,
            dict(
                **d, error=distance(p, ref), raw=distance(raw, ref), brier=brier(p, y)
            ),
        )

    rng = np.random.default_rng(710)
    candidates = [(a, s) for a in [0.5, 1.0, 1.5] for s in [1, 2, 4, 8]]
    loss = np.zeros((len(candidates), len(train), 3))
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for i, row in enumerate(train):
            for rep in range(3):
                for j in rng.permutation(len(candidates)):
                    loss[j, i, rep] = run(row, candidates[j], 600 + rep)[2]["error"]
        power, stride = candidates[np.argmin(loss.mean((1, 2)))]
        print("policy", power, stride, loss.mean((1, 2)), flush=True)
        arms = {
            "Tails": (0, 0),
            "Neural": (power, 0),
            "Tails + RB": (0, stride),
            "Neural + RB": (power, stride),
        }
        data = []
        for row in test:
            mouse, n, k, *_, gap = row
            samples = {t: [] for t in arms}
            for repeat in range(6):
                for tag in rng.permutation(list(arms)):
                    samples[tag].append(run(row, arms[tag], 700 + repeat))
            part = {}
            for tag, vals in samples.items():
                ps, raw, runs = zip(*vals)
                part[tag] = dict(runs=runs, var=variance(ps), raw_var=variance(raw))
            data.append(dict(mouse=mouse, n=n, k=k, gap=gap, **part))
    finally:
        if enabled:
            gc.enable()
    (OUT / "rao_tails.json").write_text(
        json.dumps(
            dict(arms=arms, candidates=candidates, loss=loss.tolist(), test=data),
            allow_nan=False,
        )
    )


def plot(data, arms, replica):
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(arms, ["#748baa", "#bb7538", "#41475f", "#007964"])
    ):

        def avg(key, n):
            d = [r[tag] for r in data if r["n"] == n]
            if key == "fixed":
                return np.mean([r[tag]["error"] for r in replica if r["n"] == n])
            if key == "var":
                return np.mean([r[key] for r in d])
            return np.mean([v[key] for r in d for v in r["runs"]])

        for a, k, title in zip(
            ax,
            ["error", "var", "fixed"],
            ["Marginal error (30 ms)", "Variance (30 ms)", "New movies (10,240 steps)"],
        ):
            a.bar(
                np.arange(3) + 0.2 * (j - 1.5),
                [avg(k, n) for n in (6, 9, 12)],
                0.19,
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
    fig.savefig(OUT / "rao_tails.png", dpi=150)


def replication(root, detector, event, net, rows):
    """Fixed-work test on fresh simulations after policy selection."""
    from .interval_moves import encode, prepare, matrix, mode, run_chain

    path = OUT / "rao_tails.json"
    data = json.loads(path.read_text())
    power, stride = data["arms"]["Neural + RB"]
    model = learn([r for r in rows if r[0] == 10])
    records = []
    for mouse in (11, 12):
        for n in (6, 9, 12):
            cases = prepare(detector, root, mouse, n, 8, 71000 + 100 * mouse + n)
            for k, case in enumerate(cases):
                g, y, _ = encode(event, case)
                z = matrix(g)
                start = mode(z)
                seed = 710000 + mouse * 10000 + n * 100 + k * 10
                ref = np.mean(
                    [
                        run_chain(z, s, net, tag, seed + j, blocks=6400)[0]
                        for j, (s, tag) in enumerate(
                            [(start, "Uniform"), (np.full(len(z), len(z)), "Learned")]
                        )
                    ],
                    axis=0,
                )
                row = dict(mouse=mouse, n=n, k=k)
                for tag, a in [("Tails", 0), ("Neural", power)]:
                    pairs_ = [
                        sample(
                            net, model, z, start, seed + 2 + r, a, stride, fixed=10240
                        )[:2]
                        for r in range(6)
                    ]
                    for name, est in zip([tag + " + RB", tag], zip(*pairs_)):
                        row[name] = dict(
                            error=np.mean([distance(p, ref) for p in est]),
                            var=variance(est),
                            brier=np.mean([brier(p, y.numpy()) for p in est]),
                        )
                records.append(row)
            print("fixed", mouse, n, flush=True)
    data["fixed"] = records
    for tag in data["arms"]:
        print(
            tag,
            {
                k: np.mean([r[tag][k] for r in records])
                for k in ("error", "var", "brier")
            },
        )
    path.write_text(json.dumps(data, allow_nan=False))
    plot(data["test"], data["arms"], records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    net, rows = teachers(root, detector, event)
    evaluate(net, rows)
    replication(root, detector, event, net, rows)
