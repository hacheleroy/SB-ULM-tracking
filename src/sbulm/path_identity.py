"""Path identity by conditional averaging at both ends of a connection."""

from pathlib import Path
import bisect, json, random, sys, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from .rao_tails import (
    init,
    scans,
    acceptance,
    single,
    learn,
    train_detector,
    movies,
    track,
    teachers,
    fit,
    OUT,
)
from .interval_moves import encode, prepare, matrix, mode
from .life_bridge import detect, graph


def sample(net, model, z, start, seed, power, steps, stride, burn=0):
    s, used, table, edges = init(z, start)
    rng = random.Random(seed)
    scan, pool, cum = scans(net, model, z, power)
    n = len(s)
    draws = []
    for block in range(steps // stride):
        for _ in range(stride):
            if pool and rng.random() < 0.45:
                a, b = pool[min(bisect.bisect(cum, rng.random()), len(pool) - 1)]
                if rng.random() < acceptance(table, s, a, b):
                    s[a], s[b] = s[b], s[a]
            else:
                i = (
                    rng.randrange(n)
                    if scan is None
                    else min(bisect.bisect(scan, rng.random() * scan[-1]), n - 1)
                )
                single(edges, s, used, i, rng)
        if block * stride >= burn:
            draws.append(s.copy())
    return np.array(draws)


def invert(s):
    b, n = s.shape
    inv = np.full_like(s, n)
    t, i = np.where(s < n)
    inv[t, s[t, i]] = i
    return inv


def walk(s, t, i, j, w):
    # Traverse each candidate's entire sampled suffix. No factorization
    # of marginal link probabilities across successive frames.
    n = s.shape[1]
    out = np.zeros(n * n)
    end = np.zeros(n * n)
    while len(j):
        a, b = i * n + j, s[t, j]
        out += np.bincount(a, w, minlength=n * n)
        stop = b == n
        end += np.bincount(a[stop], w[stop], minlength=n * n)
        k = ~stop
        t, i, j, w = t[k], i[k], b[k], w[k]
    return out.reshape(n, n) / len(s), end.reshape(n, n) / len(s)


def paths(z, s, rb):
    n = len(z)
    if not rb:
        t, i = np.where(s < n)
        a, e = walk(s, t, i, s[t, i], np.ones(len(t)))
        e[np.diag_indices(n)] = (s == n).mean(0)
        return a, e
    i, j = np.where(np.isfinite(z[:, :n]))
    w = np.exp(z[i, j])
    a, e = np.zeros((2, n, n))
    for k in range(0, len(s), 64):
        v = s[k : k + 64]
        free = invert(v) == n
        t, r = np.where(free[:, j] | (v[:, i] == j))
        total = 1 + np.bincount(t * n + i[r], w[r], minlength=len(v) * n)
        p, q = walk(v, t, i[r], j[r], w[r] / total[t * n + i[r]])
        q[np.diag_indices(n)] = (1 / total).reshape(len(v), n).mean(0)
        a += len(v) * p
        e += len(v) * q
    return a / len(s), e / len(s)


def estimates(z, s):
    if not np.all(z[:, -1] == 0):
        raise ValueError("zero stop logits required")
    reverse = np.column_stack([z[:, :-1].T, z[:, -1]])
    raw, end = paths(z, s, False)
    f, ef = paths(z, s, True)
    b, _ = paths(reverse, invert(s), True)
    return {"Raw": (raw, end), "Forward": (f, ef), "Both": (0.5 * (f + b.T), ef)}


def measured(root, mouse, detector):
    # Native complex samples, no re-rendering or synthetic targets.
    y = np.load(root / f"iq{mouse}.npy")
    a = y.reshape(-1, 96)
    v = np.linalg.eigh(a.conj().T @ a)[1][:, -3:]
    y = (a - a @ v @ v.conj().T).reshape(y.shape)
    b = (
        y[4:196, 4:196]
        .reshape(12, 16, 12, 16, 2, 48)
        .transpose(4, 0, 2, 5, 1, 3)
        .reshape(-1, 48, 16, 16)
    )
    scale = np.median(abs(b), axis=(1, 2, 3)).clip(1.0e-12)
    strength = np.quantile(abs(b), 0.997, axis=(1, 2, 3)) / scale
    # Exclude the outer tile ring. Four high-contrast tiles per half.
    k = np.arange(144)
    interior = k[(k % 12 > 0) & (k % 12 < 11) & (k // 12 > 0) & (k // 12 < 11)]
    selected = []
    for off in [0, 144]:
        candidates = interior + off
        selected.extend(candidates[np.argsort(-strength[candidates])[:4]])
    images = torch.tensor(
        0.18 * b[selected] / scale[selected, None, None, None], dtype=torch.cfloat
    )
    for k, img, det in zip(selected, images, detect(detector, images)):
        ids = np.full(len(det[0]), -1)
        yield int(k), (graph(img, det, ids), det, ids, None)


def check(case, net, model, event, seed):
    g, _, _ = encode(event, case)
    z = matrix(g)
    n = len(z)
    t, ids = case[1][0], case[2]
    dt = t[None, :] - t[:, None]
    far = dt >= 8
    mask = (ids[:, None] >= 0) & (ids[None, :] >= 0) & far
    truth = ids[:, None] == ids[None, :]
    start = mode(z)
    refs = []
    for j, x in enumerate([start, np.full(n, n)]):
        draws = sample(net, model, z, x, seed + j, j, 131072, 256, 32768)
        refs.append(paths(z, draws, False))
    ref, terminal = np.mean(refs, axis=0)

    def loss(a):
        return float((a * a).sum() / n)

    data = dict(
        n=n,
        far_mass=float(ref[far].sum() / n),
        gap=loss((refs[0][0] - refs[1][0])[far]),
    )
    for power, name, steps in [
        (0, "Tails", 8192),
        (1, "Neural", 8192),
        (1, "Extended", 14336),
    ]:
        runs = []
        for r in range(6):
            clock = time.process_time()
            s = sample(net, model, z, start, seed + 20 + r, power, steps, 128)
            sampling = time.process_time() - clock
            out = estimates(z, s) if name != "Extended" else {"Raw": paths(z, s, False)}
            runs.append(out)
            data.setdefault(name + "Cost", []).append(
                [sampling, time.process_time() - clock]
            )
        for method in out:
            p, e = map(np.stack, zip(*(v[method] for v in runs)))
            data[name + method] = dict(
                pair=loss(p - ref) / len(p),
                long=loss((p - ref)[:, far]) / len(p),
                terminal=loss(e - terminal) / len(p),
                variance=float(p[:, far].var(0, ddof=1).sum() / n),
                brier=(
                    float(np.mean((p[:, mask] - truth[mask]) ** 2))
                    if mask.any()
                    else None
                ),
            )
    return data


def run(root, detector, event, net, rows):
    model = learn([r for r in rows if r[0] == 10])
    records = []
    for mouse in [11, 12]:
        for tag, cases in [
            ("Native", measured(root, mouse, detector)),
            ("Hybrid", enumerate(prepare(detector, root, mouse, 9, 8, 72000 + mouse))),
        ]:
            for k, case in cases:
                r = check(
                    case,
                    net,
                    model,
                    event,
                    mouse * 100000 + (tag == "Hybrid") * 50000 + k * 100,
                )
                records.append(dict(mouse=mouse, tag=tag, tile=k, **r))
                print(
                    mouse,
                    tag,
                    k,
                    r["n"],
                    r["NeuralRaw"]["long"],
                    r["NeuralBoth"]["long"],
                    flush=True,
                )
    (OUT / "path_identity.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (key, label, c) in enumerate(
        zip(
            ["TailsRaw", "NeuralRaw", "NeuralForward", "NeuralBoth", "ExtendedRaw"],
            [
                "Tails",
                "Neural",
                "Neural + forward RB",
                "Two-sided RB",
                "Longer neural chain",
            ],
            ["#748baa", "#bb7538", "#41475f", "#007964", "#815580"],
        )
    ):
        for a, k, title in zip(
            ax,
            ["pair", "long", "variance"],
            ["All same-path pairs", "At least 8 frames apart", "Long-range variance"],
        ):
            vals = [
                np.mean(
                    [
                        r[key][k]
                        for r in records
                        if r["tag"] == tag and (m == 0 or r["mouse"] == m)
                    ]
                )
                for tag, m in [("Hybrid", 0), ("Native", 11), ("Native", 12)]
            ]
            a.bar(np.arange(3) + 0.16 * (j - 2), vals, 0.15, label=label, color=c)
            a.set(
                xticks=range(3),
                xticklabels=["Hybrid", "Mouse 11", "Mouse 12"],
                title=title,
            )
            a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "path_identity.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
