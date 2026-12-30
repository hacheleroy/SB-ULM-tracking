"""Neural triangular transport on DAG path covers, with global or blocked MH."""

import json, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from .coherent_control import (
    OUT,
    compile_control,
    terms,
    inputs,
    sample,
    incidence,
    load_net,
    reconcile,
    coefficients,
    violations,
    measured,
    learn,
    encode,
    matrix,
    mode,
    train_detector,
    movies,
    track,
    teachers,
    fit,
)


def design(z, t):
    # Approximate future competition by a backward pass. The adjustment
    # depends only on the graph. Feasibility is exact at sampling time.
    n = len(z)
    if np.any(z[:, n] != 0):
        raise ValueError("stop must have unit mass")
    k = np.isfinite(z).sum(1).max()
    dest = np.full((n, k), n, int)
    base = np.full((n, k), -np.inf)
    feats = np.zeros((n, k, 7))
    free = np.ones(n + 1)
    for i in reversed(range(n)):
        j = np.flatnonzero(np.isfinite(z[i]))
        a = z[i, j]
        w = np.exp(a) * free[j]
        p = w / w.sum()
        dest[i, : len(j)] = j
        base[i, : len(j)] = a
        f = np.log(free[j].clip(1e-14))
        feats[i, : len(j)] = np.column_stack(
            [
                a / 10,
                f / 5,
                p,
                np.exp(a) / np.exp(a).sum(),
                np.full(len(j), p.max()),
                np.full(len(j), p[-1]),
                (np.r_[t, t[i]][j] - t[i]) / 8,
            ]
        )
        free[j[:-1]] *= 1 - p[:-1]
    return dest, base, torch.Tensor(feats)


def network():
    return nn.Sequential(
        nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )


def logits(net, x):
    return net(x).squeeze(-1) + 5 * x[..., 1]


def train(records):
    torch.manual_seed(77)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    rng = np.random.default_rng(77)
    history = []
    for step in range(500):
        dest, base, x, s, w = records[step % len(records)]
        a = rng.choice(len(s), 256, p=w)
        i = rng.integers(len(dest), size=len(a))
        j = dest[i]
        # At time i every non-stop destination occupied earlier is masked.
        owner = np.full((len(a), len(dest) + 1), len(dest))
        owner[np.arange(len(a))[:, None], s[a]] = np.arange(len(dest))
        owner[:, -1] = len(dest)
        visible = owner[np.arange(len(a))[:, None], j] >= i[:, None]
        y = (j == s[a, i, None]).argmax(1)
        scores = torch.Tensor(np.where(visible, base[i], -np.inf)) + logits(model, x[i])
        loss = nn.functional.cross_entropy(scores, torch.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            history.append(float(loss.detach()))
    return model.eval(), history


def transport(design, score, s, block, rng, correct=True):
    """Sweep fixed row blocks. Each MH ratio uses both sequential normalizers."""
    dest, base, _ = design
    m, n = s.shape
    out = s.copy()
    rows = np.arange(m)
    used = np.zeros((m, n + 1), bool)
    used[rows[:, None], s] = True
    used[:, n] = False
    ok = changed = attempts = 0
    for start in range(0, n, block):
        stop = min(start + block, n)
        old = out[:, start:stop].copy()
        used[rows[:, None], old] = False
        fwd = used.copy()
        rev = used.copy()
        new = np.empty_like(old)
        ratio = np.zeros(m)
        for k, i in enumerate(range(start, stop)):
            j = dest[i]
            w = np.exp(score[i] - score[i].max())
            a = (~fwd[:, j]) * w
            b = (~rev[:, j]) * w
            total = a.cumsum(1)
            p = (total <= rng.random(m)[:, None] * total[:, -1:]).sum(1)
            q = (j == old[:, k, None]).argmax(1)
            new[:, k] = j[p]
            ratio += (
                base[i, p]
                - base[i, q]
                + np.log(b[rows, q] / b.sum(1))
                - np.log(a[rows, p] / total[:, -1])
            )
            fwd[rows, j[p]] = True
            rev[rows, j[q]] = True
            fwd[:, n] = rev[:, n] = False
        accept = np.log(rng.random(m)) < ratio
        different = (new != old).any(1)
        ok += int((accept & different).sum())
        changed += int(different.sum())
        attempts += m
        if not correct:
            accept[:] = True
        out[:, start:stop] = np.where(accept[:, None], new, old)
        used = np.where(accept[:, None], fwd, rev)
    return out, (ok, changed, attempts)


def tracks(s, t):
    n = len(t)
    unique = set()
    for row in s.tolist():
        used = set(row)
        for i in range(n):
            if i in used:
                continue
            u = i
            a = []
            while u < n:
                a.append(u)
                u = row[u]
            if t[a[-1]] - t[i] >= 8:
                unique.add(tuple(a))
    return unique


def run(root, detector, event, net, rows):
    selector = learn([r for r in rows if r[0] == 10])
    cv = load_net()
    result = []
    records = []
    clock = lambda: time.process_time() * 1000
    with tempfile.TemporaryDirectory() as folder:
        fn = compile_control(folder)
        for mouse in [10, 11, 12]:
            for k, case in measured(root, mouse, detector):
                z = matrix(encode(event, case)[0])
                t = case[1][0].astype(int)
                n = len(z)
                ids, x = inputs(z, t)
                far = t[ids[1]] - t[ids[0]] >= 8
                seed = mouse * 100000 + k * 100
                start = mode(z)
                tick = clock()
                d = design(z, t)
                base_setup = clock() - tick
                if mouse == 10:
                    for r in range(4):
                        s = sample(
                            net, selector, z, start, seed + 20 + r, 1, 14336, 128
                        )
                        v = terms(fn, z, s, t)[:, ids[0], ids[1]]
                        signed = v[0] + (
                            coefficients(cv, x, False).detach().numpy() * v[1:].T
                        ).sum(1)
                        w = reconcile(s, t, ids, v[0], signed)[1]
                        records.append((*d, s, w))
                    continue
                with torch.no_grad():
                    scores = d[1] + logits(model, d[2]).numpy()
                setup = clock() - tick
                ref = np.mean(
                    [
                        incidence(
                            sample(
                                net, selector, z, init, seed + j, j, 131072, 256, 32768
                            ),
                            t,
                            ids,
                        ).mean(0)
                        for j, init in enumerate((start, np.full(n, n)))
                    ],
                    0,
                )
                data = dict(mouse=mouse, tile=k, n=n)
                tags = [
                    "Raw",
                    "Long",
                    "Proposal",
                    "Global",
                    "Plain8",
                    "Learned8",
                    "Cold1",
                    "Cold3",
                ]
                vals = {tag: [] for tag in tags}
                stats = {tag: [] for tag in tags}
                for r in range(6):
                    tick = clock()
                    s = sample(net, selector, z, start, seed + 20 + r, 1, 14336, 128)
                    common = clock() - tick
                    originals = {a.tobytes() for a in s}
                    old = incidence(s, t, ids)
                    known = tracks(s, t)
                    for tag in tags:
                        tick = clock()
                        rng = np.random.default_rng(seed + 770 + r)
                        if tag == "Raw":
                            draws = s
                            info = (0, 0, 0)
                        elif tag == "Long":
                            draws = sample(
                                net, selector, z, start, seed + 20 + r, 1, 23040, 128
                            )
                            info = (0, 0, 0)
                        elif tag in ("Proposal", "Cold1", "Cold3"):
                            draws, _ = transport(
                                d, scores, np.full_like(s, n), n, rng, False
                            )
                            info = np.zeros(3, int)
                            for _ in range(
                                {"Proposal": 0, "Cold1": 1, "Cold3": 3}[tag]
                            ):
                                draws, stats_step = transport(d, scores, draws, 8, rng)
                                info += stats_step
                            info = info.tolist()
                        else:
                            draws, info = transport(
                                d,
                                d[1] if tag == "Plain8" else scores,
                                s,
                                8 if tag.endswith("8") else n,
                                rng,
                                True,
                            )
                        h = incidence(draws, t, ids)
                        p = h.mean(0)
                        elapsed = clock() - tick
                        # Proposal can run from any feasible input, including a
                        # repeated all-stop cover. The entire block is released.
                        cpu = (
                            elapsed
                            + (
                                common
                                if tag in ("Raw", "Global", "Plain8", "Learned8")
                                else 0
                            )
                            + (0 if tag in ("Raw", "Long", "Plain8") else setup)
                            + (base_setup if tag == "Plain8" else 0)
                        )
                        assert violations(p, ids, t) == (0, 0)
                        stats[tag].append(
                            dict(
                                cpu=cpu,
                                accepted=info[0],
                                changed=info[1],
                                attempts=info[2],
                                novel=sum(a.tobytes() not in originals for a in draws),
                                count=len(draws),
                                new_tracks=len(tracks(draws, t) - known),
                                unique=len({a.tobytes() for a in draws}),
                                new_pairs=int((h.any(0) & ~old.any(0) & far).sum()),
                            )
                        )
                        vals[tag].append(p)
                for tag, a in vals.items():
                    a = np.stack(a)[:, far]
                    err = a - ref[far]
                    data[tag] = dict(
                        long=float((err**2).sum() / len(a) / n),
                        variance=float(a.var(0, ddof=1).sum() / n),
                        mean_error=float((err.mean(0) ** 2).sum() / n),
                        runs=stats[tag],
                    )
                result.append(data)
                print(
                    mouse, k, [round(data[tag]["long"], 5) for tag in tags], flush=True
                )
            if mouse == 10:
                model, history = train(records)
                print(history, flush=True)
    (OUT / "discrete_redraw.json").write_text(
        json.dumps(
            dict(
                rows=result,
                history=history,
                weights={k: v.tolist() for k, v in model.state_dict().items()},
            ),
            allow_nan=False,
        )
    )
    plot(result, tags)


def plot(rows, tags):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    colors = [
        "#64748b",
        "#91a3bd",
        "#bd6e3a",
        "#97507b",
        "#5874a6",
        "#08796a",
        "#18a894",
        "#114742",
    ]
    for b, key, title in zip(
        ax,
        ["long", "new_tracks", "cpu"],
        ["Long-range error", "Distinct new long tracks", "Median CPU (ms)"],
    ):
        y = []
        for tag in tags:
            u = [a for r in rows for a in r[tag]["runs"]]
            if key == "long":
                y.append(np.mean([r[tag][key] for r in rows]))
            elif key == "new_tracks":
                y.append(np.mean([v[key] for v in u]))
            else:
                y.append(np.median([v[key] for v in u]))
        b.bar(range(len(tags)), y, color=colors)
        b.set(title=title, xticks=range(len(tags)), xticklabels=tags)
        b.tick_params(axis="x", labelrotation=48, labelsize=9)
        b.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "discrete_redraw.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    detector = train_detector(movies(track(np.load(root / "iq10.npy")), 320, 630))
    event = fit(root, detector)
    run(root, detector, event, *teachers(root, detector, event))
