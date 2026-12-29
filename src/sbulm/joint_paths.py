"""Joint selection of endpoint pairs and internal bridges with auxiliary-list MH."""

from pathlib import Path
import math, random, sys, json, time, gc, bisect
import numpy as np
import torch
import matplotlib.pyplot as plt
from .endpoint_paths import (
    routes,
    init,
    pairs,
    acceptance,
    single,
    learn_law,
    bridge,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    OUT,
    distance,
    brier,
)

K = 8


def menu(z, s, anchors):
    options = []
    for a, b in anchors:
        entry = routes(z, s, a, b)
        if entry is None:
            continue
        links, gains, masks = entry
        ds = [sum(gains[i] for i in m) for m in masks]
        endpoint = (max(-12.0, min(0.0, max(ds))), math.log(len(ds)))
        for m, d in zip(masks, ds):
            f = endpoint + (max(-12.0, min(0.0, d)), min(12.0, max(0.0, d)), len(m) / 2)
            options.append(((a, b, m), [links[i] for i in m], d, f))
    return options


def flip(s, move):
    for a, b in move[1]:
        s[a], s[b] = s[b], s[a]


def loglaw(actions, w):
    logits = [sum(a * b for a, b in zip(m[3], w)) for m in actions]
    peak = max(logits)
    total = peak + math.log(sum(math.exp(x - peak) for x in logits))
    return [x - total for x in logits]


def back(z, s, anchors, move):
    flip(s, move)
    try:
        rev = menu(z, s, anchors)
        j = next(j for j, m in enumerate(rev) if m[0] == move[0])
        return rev, j
    finally:
        flip(s, move)


def step(z, s, anchors, w, rng):
    # Condition on this same state-independent list in both directions.
    options = menu(z, s, anchors)
    if not options:
        return 0, 0, 0
    lp = loglaw(options, w)
    i = rng.choices(range(len(options)), weights=[math.exp(x) for x in lp])[0]
    m = options[i]
    rev, j = back(z, s, anchors, m)
    ratio = loglaw(rev, w)[j] - lp[i]
    accepted = int(rng.random() < math.exp(min(0.0, m[2] + ratio)))
    if accepted:
        flip(s, m)
    return 1, accepted, int(len({v[0][:2] for v in options}) > 1)


def pool_weights(net, z):
    pool, x = pairs(z)
    if not pool:
        return pool, []
    with torch.no_grad():
        prob = net(torch.Tensor(x)).flatten().sigmoid().numpy().astype(float)
    return pool, np.cumsum(0.9 * prob / prob.sum() + 0.1 / len(pool)).tolist()


def shortlist(rng, pool, cum):
    return tuple(dict.fromkeys(rng.choices(pool, cum_weights=cum, k=K)))


def train_joint(rows, net):
    # Enumerate both normalization sums for each action on pilot covers.
    rng = random.Random(690)
    groups = []
    records = []

    def add(opts):
        groups.append([m[3] for m in opts])
        return len(groups) - 1

    for mouse, _, _, z, start, *_ in rows:
        if mouse != 10:
            continue
        pool, cum = pool_weights(net, z)
        s, used, table, edges = init(z, start)
        for k in range(24):
            for _ in range(3 * len(s)):
                if rng.random() < 0.55:
                    single(edges, s, used, rng.randrange(len(s)), rng)
                else:
                    a, b = rng.choices(pool, cum_weights=cum)[0]
                    if rng.random() < acceptance(table, s, a, b):
                        s[a], s[b] = s[b], s[a]
            if k < 4:
                continue
            for _ in range(48):
                anchors = shortlist(rng, pool, cum)
                opts = menu(table, s, anchors)
                if not opts:
                    continue
                g = add(opts)
                for i, m in enumerate(opts):
                    rev, j = back(table, s, anchors, m)
                    records.append((g, i, add(rev), j, m[2], len(m[1])))
    x = torch.zeros((len(groups), max(map(len, groups)), 5), dtype=torch.double)
    valid = torch.zeros(x.shape[:2], dtype=torch.bool)
    for i, f in enumerate(groups):
        x[i, : len(f)] = torch.tensor(f, dtype=x.dtype)
        valid[i, : len(f)] = True
    g, i, h, j, d, length = torch.tensor(records, dtype=x.dtype).T
    g, i, h, j = [t.long() for t in (g, i, h, j)]
    w = torch.zeros(5, dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.04)
    for _ in range(120):
        logq = (x @ w).masked_fill(~valid, -torch.inf).log_softmax(1)
        # Expected accepted number of swaps per nonempty shortlist.
        objective = (length * torch.minimum(logq[g, i], d + logq[h, j]).exp()).sum() / (
            len(groups) - len(records)
        )
        loss = -objective + 0.002 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().tolist(), len(groups) - len(records), len(records)


def timed(z, start, net, seed, tag, w, old):
    s, used, table, edges = init(z, start)
    rng = random.Random(seed)
    hist = np.zeros_like(z)
    rows = np.arange(len(s))
    clock = time.process_time_ns
    tick = clock()
    pool, cum = pool_weights(net, z)
    elapsed = (clock() - tick) / 1e6
    trials = offered = hits = multiple = steps = 0
    rate = {
        "Tails": 0.0,
        "Previous": 0.2,
        "Uniform": 0.025,
        "Joint": 0.025,
        "Frequent": 0.2,
    }[tag]
    weights = w if tag != "Uniform" else [0.0] * 5
    while elapsed < 30.0:
        for _ in range(32):
            if pool and rng.random() < 0.45:
                if rate and rng.random() < rate:
                    trials += 1
                    if tag == "Previous":
                        a, b = rng.choices(pool, cum_weights=cum)[0]
                        n, m = bridge(table, s, a, b, old, rng)
                        offered += int(n > 0)
                        hits += int(m > 0)
                    else:
                        v, u, r = step(
                            table, s, shortlist(rng, pool, cum), weights, rng
                        )
                        offered += v
                        hits += u
                        multiple += r
                else:
                    a, b = pool[min(bisect.bisect(cum, rng.random()), len(pool) - 1)]
                    if rng.random() < acceptance(table, s, a, b):
                        s[a], s[b] = s[b], s[a]
            else:
                single(edges, s, used, rng.randrange(len(s)), rng)
        hist[rows, s] += 1
        steps += 32
        elapsed = (clock() - tick) / 1e6
    if not steps:
        hist[rows, start] = 1
    return hist / max(1, steps // 32), dict(
        ms=elapsed,
        steps=steps,
        attempts=trials,
        available=offered,
        accepted=hits,
        multiple=multiple,
    )


def evaluate(net, rows):
    w, n, m = train_joint(rows, net)
    old, _ = learn_law(rows)
    print(w, n, m, flush=True)
    tags = ["Tails", "Previous", "Uniform", "Joint", "Frequent"]
    data = []
    rng = np.random.default_rng(692)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for mouse, count, k, z, start, seed, y, ref, gap in rows:
            if mouse == 10:
                continue
            r = {tag: [] for tag in tags}
            for repeat in range(4):
                for tag in rng.permutation(tags):
                    p, d = timed(z, start, net, seed + 300 + repeat, tag, w, old)
                    r[tag].append(dict(**d, error=distance(p, ref), brier=brier(p, y)))
            data.append(dict(mouse=mouse, n=count, k=k, **r))
    finally:
        if enabled:
            gc.enable()
    (OUT / "joint_paths.json").write_text(
        json.dumps(
            dict(weights=w, training_lists=n, actions=m, test=data), allow_nan=False
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(tags, ["#748baa", "#bb7538", "#aa87b2", "#007964", "#41475f"])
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
            ["accepted", "error", "steps"],
            [
                "Accepted blocks per run",
                "Squared marginal error",
                "Proposals per 30 ms",
            ],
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
    fig.savefig(OUT / "joint_paths.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    evaluate(*teachers(root, detector, fit(root, detector)))
