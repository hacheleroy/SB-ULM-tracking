"""Learn continuation potentials on ULTRA-SR demos with differentiable matching BP."""

from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.optimize import minimize
import torch
from .ultra_sr import (
    OUT,
    prepare,
    observations,
    train,
    features,
    edges,
    path_readout,
    compile_control,
    frozen,
    assign,
    metrics,
    counts,
    belief,
)

METHODS = ("Original", "Plus6", "Scalar", "Adaptive")
NAMES = [
    "intercept",
    "gap",
    "contrast",
    "intensity",
    "crowding",
    "support",
    "competition",
]
HORIZONS = (1, 4, 8)


def build(frames, r, beta):
    """No identities or reference coordinates. All distances in mm."""
    offsets = np.r_[0, np.cumsum(list(map(len, frames)))]
    n = offsets[-1]
    chunks = []
    for t in range(len(frames) - 1):
        i, j, d, x = features(frames, t, r)
        chunks.append(
            (
                i + offsets[t],
                j + offsets[t + 1],
                np.clip(x @ beta, -10, 10),
                np.zeros(len(i)),
            )
        )
        if t + 2 < len(frames):
            i, j, d = edges(frames[t], frames[t + 2], 2.0)
            chunks.append(
                (i + offsets[t], j + offsets[t + 2], -1 - d / (2 * r), np.ones(len(i)))
            )
    i, j, s, gap = [np.concatenate(z) for z in zip(*chunks)]
    # Only node-level features can change continuation and birth odds.
    # The unadjusted score still sets the relative preference in a swap.
    obs = np.vstack(frames)
    count = np.concatenate(
        [
            cKDTree(a[:, :2]).query_ball_point(a[:, :2], 2 * r, return_length=True)
            for a in frames
        ]
    )

    def stats(nodes):
        best = np.full(n, -4.0)
        mask = gap == 0
        np.maximum.at(best, nodes[mask], s[mask])
        degree = np.bincount(nodes[mask], minlength=n)
        return np.column_stack(
            [
                np.clip(obs[:, 2] - 2.5, -2, 2),
                np.clip((obs[:, 3] - 0.5) * 4, -2, 2),
                np.log(np.maximum(1, count)),
                np.clip(best / 2, -2, 2),
                np.log1p(degree),
            ]
        )

    a = (stats(i)[i] + stats(j)[j]) / 2
    x = np.column_stack([np.ones(len(gap)), gap, a])
    return offsets, i, j, s, x


def tensor_graph(graph, ids):
    offsets, i, j, base, x = graph
    n = int(offsets[-1])
    blocks = []
    targets = []
    for t in range(len(ids)):
        for d in (1, 2):
            if t + d >= len(ids):
                continue
            u, v = offsets[t], offsets[t + d]
            ix = np.flatnonzero(
                (i >= u) & (i < offsets[t + 1]) & (j >= v) & (j < offsets[t + d + 1])
            )
            blocks.append(
                (
                    t,
                    t + d,
                    torch.as_tensor(ix),
                    torch.as_tensor(i[ix] - u),
                    torch.as_tensor(j[ix] - v),
                )
            )
        for d in HORIZONS:
            if t + d < len(ids):
                y = (ids[t][:, None] == ids[t + d][None, :]) & (ids[t][:, None] >= 0)
                targets.append((t, t + d, torch.tensor(y, dtype=torch.float64)))
    return (
        n,
        *map(torch.as_tensor, (i, j, base, x)),
        list(map(len, ids)),
        blocks,
        targets,
    )


def torch_bp(n, i, j, s, steps):
    w = s.exp()
    b = torch.ones_like(w)
    zero = w.new_zeros(n)
    for _ in range(steps):
        wb = w * b
        a = w / (1 + (zero.index_add(0, i, wb)[i] - wb).clamp_min(0))
        b = 1 / (1 + (zero.index_add(0, j, a)[j] - a).clamp_min(0))
    wb = w * b
    return wb / (1 + zero.index_add(0, i, wb)[i])


def risk(theta, record, steps=16):
    n, i, j, base, x, sizes, blocks, targets = record
    weights = torch_bp(n, i, j, base + (x[:, : len(theta)] @ theta).clamp(-8, 8), steps)
    link = {}
    for t, u, index, a, b in blocks:
        link[t, u] = weights.new_zeros((sizes[t], sizes[u])).index_put(
            (a, b), weights[index]
        )
    cache = {}
    losses = {d: [] for d in HORIZONS}
    for t, end, y in targets:
        for u in range(t + 1, end + 1):
            if (t, u) in cache:
                continue
            p = link[t, u] if u == t + 1 else cache[t, u - 1] @ link[u - 1, u]
            if u >= t + 2:
                p = p + (link[t, u] if u == t + 2 else cache[t, u - 2] @ link[u - 2, u])
            cache[t, u] = p
        # Include the no-counterpart outcome. Even a spurious source must stop.
        err = cache[t, end] - y
        losses[end - t].append((err.square().sum(1) + err.sum(1).square()).mean())
    return torch.stack([torch.stack(v).mean() for v in losses.values()]).mean()


def learn(dev, r, beta):
    frames, ids, _ = observations(*dev, r, False)
    graphs = [tensor_graph(build(frames[a::2], r, beta), ids[a::2]) for a in (0, 1)]
    params = {"Original": [0.0], "Plus6": [6.0]}
    history = {}
    for name, p in [("Scalar", 1), ("Adaptive", len(NAMES))]:
        history[name] = []

        def obj(v):
            theta = torch.tensor(v, dtype=torch.float64, requires_grad=True)
            loss = sum(risk(theta, g) for g in graphs) / len(graphs)
            penalty = 0.0002 * theta[0] ** 2 + 0.002 * theta[1:].square().sum()
            value = loss + penalty
            value.backward()
            history[name].append([loss.item(), penalty.item()])
            return value.item(), theta.grad.numpy()

        fit = minimize(
            obj,
            np.zeros(p),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8, 8)] + [(-4, 4)] * (p - 1),
            options={"ftol": 1e-9, "maxiter": 80},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        params[name] = fit.x.tolist()
    return dict(params=params, loss=history, features=NAMES, base=beta.tolist())


def adjust(s, x, theta):
    return s + np.clip(x[:, : len(theta)] @ theta, -8, 8)


def continuation_scores(P, u, v):
    """P is dense from all sources to all destinations at one horizon."""
    # Keep every peak, even when it did not match a reference bubble.
    truth = (u[:, None] == v[None, :]) & (u[:, None] >= 0)
    usable = (u[:, None] >= 0) & (v[None, :] >= 0)
    err = P - truth
    mass = P.sum(1)
    true_mass = P[truth].sum()
    has = truth.any(1)
    absent = (u >= 0) & ~has
    return np.array(
        [
            len(u),
            has.sum(),
            (err**2).sum(),
            (err[usable] ** 2).sum(),
            ((mass - has) ** 2).sum(),
            true_mass,
            mass.sum() - true_mass,
            absent.sum(),
            mass[absent].sum(),
            (mass[absent] > 0.5).sum(),
            (mass[has] > 0.5).sum(),
            np.count_nonzero(mass > 1 + 1e-8),
        ],
        float,
    )


def summarize(v):
    n, pos, sse, valid, null, right, wrong, absent, false, fp, tp, over = v
    return dict(
        sources=int(n),
        positive=int(pos),
        no_match=int(absent),
        sse=sse,
        valid_sse=valid,
        loss=valid / max(pos, 1),
        brier=(sse + null) / max(n, 1),
        true_mass=right / max(pos, 1),
        wrong_mass_per_source=wrong / max(n, 1),
        false_continuation=false / max(absent, 1),
        false_rate=fp / max(absent, 1),
        sensitivity=tp / max(pos, 1),
        overshoot=int(over),
    )


def blocks(graph, theta):
    offsets, i, j, s, x = graph
    w = np.exp(adjust(s, x, theta))
    p = belief(i, j, w)
    A = csr_matrix((p, (i, j)), shape=(offsets[-1], offsets[-1]))
    idx = [slice(l, h) for l, h in zip(offsets, offsets[1:])]
    return {
        (t, t + d): A[a, idx[t + d]]
        for t, a in enumerate(idx)
        for d in (1, 2)
        if t + d < len(idx)
    }


def endpoint(P, t, d):
    # Propagate backwards from a fixed final frame, summing over skips.
    last = t + d
    path = {last - 1: P[last - 1, last].toarray()}
    for k in range(last - 2, t - 1, -1):
        gap = P[k, k + 2]
        path[k] = P[k, k + 1] @ path[k + 1] + (
            gap.toarray() if k + 2 == last else gap @ path[k + 2]
        )
        path.pop(k + 2, None)
    return path[t]


def reliability(predictions):
    # All real, localized sources. Distinguish missing peaks from missing labels.
    data = np.vstack(predictions)
    p, y, visible = data.T
    present = y == 1
    absent = ~present
    order = np.argsort(-p, kind="stable")
    # Group ties before reading the sensitivity / false positive curve.
    ends = np.r_[np.diff(p[order]) != 0, True]
    hit = np.r_[0, np.cumsum(present[order])[ends]] / present.sum()
    false = np.r_[0, np.cumsum(absent[order])[ends]] / absent.sum()
    ix = np.searchsorted(hit, 0.5)
    mix = (0.5 - hit[ix - 1]) / (hit[ix] - hit[ix - 1])
    table = []
    for group in np.array_split(order[::-1], 10):
        table.append([len(group), float(p[group].mean()), float(y[group].mean())])

    def stratum(mask):
        return [int(mask.sum()), float(p[mask].mean()) if mask.any() else None]

    return dict(
        auc=float(np.sum(np.diff(false) * (hit[:-1] + hit[1:]) / 2)),
        fpr50=float(false[ix - 1] * (1 - mix) + false[ix] * mix),
        calibration=table,
        matched=stratum(present),
        missed=stratum(absent & (visible == 1)),
        absent=stratum(absent & (visible == 0)),
    )


def full_field(frames, ids, r, fit, truth=None):
    results = {n: [] for n in METHODS}
    preds = {n: [] for n in METHODS}
    for start in range(0, len(frames), 10):
        seg = frames[start : start + 10]
        graph = build(seg, r, np.array(fit["base"]))
        for name, theta in fit["params"].items():
            P = blocks(graph, theta)
            pair_counts = []
            for l in range(9):
                a = P[l, l + 1].tocoo()
                q = assign(*a.shape, a.row, a.col, 2 * a.data - 1)
                pair_counts.append(
                    counts(seg[l], seg[l + 1], ids[start + l], ids[start + l + 1], q)
                )
            rec = {"links": np.sum(pair_counts, axis=0)}
            for d in HORIZONS:
                values = []
                for t in (0, 1):
                    u, v = ids[t + start], ids[t + start + d]
                    probs = endpoint(P, t, d)
                    values.append(continuation_scores(probs, u, v))
                    if d == 8 and truth is not None:
                        ok = u >= 0
                        preds[name].append(
                            np.column_stack(
                                [
                                    probs[ok].sum(1),
                                    np.isin(u[ok], v),
                                    np.isin(u[ok], truth[t + start + d][:, 0]),
                                ]
                            )
                        )
                rec[str(d)] = sum(values)
            results[name].append(rec)

    def report(rows):
        return dict(
            links=metrics(sum(x["links"] for x in rows)),
            **{str(d): summarize(sum(x[str(d)] for x in rows)) for d in HORIZONS},
        )

    return {
        n: dict(
            **report(rows),
            diagnostics=reliability(preds[n]) if truth is not None else None,
            windows=[report(rows[k : k + 5]) for k in range(0, len(rows), 5)],
        )
        for n, rows in results.items()
    }


def tiles(frames, ids, r, fit, model, fn, k):
    # Reuse the exact selection and random seeds of ultra_sr.long_test.
    ref = json.loads((OUT / "ultra_sr.json").read_text())[f"simu{k}"]["long"]
    width = 5.0 if k == 1 else 0.8
    rows = []
    for start in range(0, 500, 50):
        seg = frames[start : start + 48]
        t = np.repeat(np.arange(48), list(map(len, seg)))
        cells = np.floor(np.vstack(seg)[:, :2] / width).astype(int)
        cell, idx, count = np.unique(
            cells, axis=0, return_counts=True, return_inverse=True
        )
        idx = idx.ravel()
        offsets, i, j, s, x = build(seg, r, np.array(fit["base"]))
        for tile in np.argsort(-count, kind="stable")[:2]:
            previous = ref[len(rows)]
            assert (
                previous["start"] == start and previous["cell"] == cell[tile].tolist()
            )
            keep = idx == tile
            valid = keep[i] & keep[j]
            n = int(keep.sum())
            u = t[keep]
            ix = np.cumsum(keep) - 1
            pairs = np.where(u[None, :] - u[:, None] >= 8)
            truth = np.concatenate(ids[start : start + 48])[keep]
            a, b = truth[pairs[0]], truth[pairs[1]]
            good = (a >= 0) & (b >= 0)
            y = (a == b)[good]
            row = dict(start=start, cell=cell[tile].tolist(), positive=int(y.sum()))
            assert row["positive"] == previous["positives"]
            for name, theta in fit["params"].items():
                if name in ("Original", "Plus6"):
                    row[name] = previous[
                        "Control" if name == "Original" else "ShiftControl"
                    ]["sse"]
                    continue
                z = np.full((n, n + 1), -np.inf)
                z[:, -1] = 0
                z[ix[i[valid]], ix[j[valid]]] = adjust(s[valid], x[valid], theta)
                samples = path_readout(
                    fn, z, u, pairs, model, 800000 * k + start * 1000 + int(tile)
                )
                row[name] = float(
                    np.mean([np.sum((v[good] - y) ** 2) for _, v in samples])
                )
            rows.append(row)

    def score(sub):
        return {
            name: sum(row[name] for row in sub) / sum(row["positive"] for row in sub)
            for name in METHODS
        }

    top = max(rows, key=lambda a: a["positive"])
    return dict(
        rows=rows,
        all=score(rows),
        omit_largest=score([w for w in rows if w is not top]),
    )


def synthetic(seed, r, drop):
    """Point tracks on random crossing curves. No ultrasound renderer."""
    rng = np.random.default_rng(seed)
    size = 12.0
    paths = []
    for h in range(8):
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = direction[::-1] * [1, -1]
        speed = rng.uniform(0.06, 0.68)
        lateral = rng.uniform(-2, 2)
        phase = rng.uniform(0, 2 * np.pi)
        for a in rng.uniform(-9, 6, 12):
            q = a + np.arange(10) * speed
            xy = (
                q[:, None] * direction
                + (lateral + 0.4 * np.sin(0.8 * q + phase))[:, None] * normal
            )
            end = rng.geometric(0.04)
            contrast = rng.uniform(0.3, 0.85)
            paths.append((xy, end, contrast))
    frames = []
    ids = []
    for t in range(10):
        obs = []
        labels = []
        for i, (xy, end, c) in enumerate(paths):
            pos = xy[t] + rng.normal(0, 0.27 * r, 2)
            signal = np.clip(c + rng.normal(0, 0.07), 0.1, 1)
            strength = 1 + 3 * signal + rng.normal(0, 0.3)
            miss = rng.random() < drop
            if t < end and np.max(np.abs(xy[t])) < size / 2 and not miss:
                obs.append([*pos, strength, signal])
                labels.append(i)
        for _ in range(rng.poisson(12)):
            obs.append(
                [
                    *rng.uniform(-size / 2, size / 2, 2),
                    rng.uniform(1, 3),
                    rng.uniform(0.2, 0.6),
                ]
            )
            labels.append(-1)
        order = np.argsort(np.asarray(obs)[:, 0])
        frames.append(np.array(obs)[order])
        ids.append(np.array(labels)[order])
    return frames, ids


def stress(r, fit):
    tests = []
    for seed in range(8100, 8132):
        for drop in [0.1, 0.4]:
            frames, ids = synthetic(seed, r, drop)
            result = full_field(frames, ids, r, fit)
            tests.append(
                dict(
                    seed=seed,
                    drop=drop,
                    **{n: result[n]["8"]["brier"] for n in METHODS},
                )
            )
    return tests


def run(root):
    torch.set_num_threads(1)
    model = frozen()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        fn = compile_control(tmp)
        for k in (1, 2):
            cfg, dev, test = prepare(root, k)
            r = cfg["r"]
            beta = train(dev, r, False)[1]
            fit = learn(dev, r, beta)
            frames, ids, _ = observations(*test, r, False)
            field = full_field(frames, ids, r, fit, test[1])
            long = tiles(frames, ids, r, fit, model, fn, k)
            result[f"simu{k}"] = dict(
                fit=fit, field=field, tiles=long, stress=stress(r, fit)
            )
            print(
                k,
                fit["params"]["Adaptive"],
                field["Adaptive"]["8"]["brier"],
                flush=True,
            )
    return result


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ["#647486", "#AB4B13", "#7262AB", "#00766C"]
    labels = ["Original", "Fixed +6", "Learned scalar", "Adaptive"]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
    for k, row in enumerate(ax):
        movie = data[f"simu{k+1}"]
        for j, name in enumerate(METHODS):
            f = movie["field"][name]
            col = colors[j]
            xx = np.array(HORIZONS) * 20
            row[0].plot(
                xx,
                [f[str(d)]["brier"] for d in HORIZONS],
                "-o",
                color=col,
                label=labels[j],
                lw=2 if j == 3 else 1.4,
                ms=5,
            )
            table = np.array(f["diagnostics"]["calibration"])
            row[1].plot(table[:, 1], table[:, 2], "-o", lw=1.5, color=col, ms=3.4)
            val = f["diagnostics"]["fpr50"]
            row[2].barh(j, val, color=col, height=0.58)
            row[2].text(val + 0.005, j, f"{100*val:.1f}%", va="center", fontsize=9)
        row[0].set(xticks=xx, ylim=(0.32, 0.84), yticks=[0.4, 0.5, 0.6, 0.7, 0.8])
        row[0].set_ylabel(["2.84 MHz", "7.24 MHz"][k], weight="bold", labelpad=8)
        row[1].plot([0, 1], [0, 1], ls="--", color="#6C7679", zorder=0, lw=1)
        row[1].set(
            xlim=(-0.03, 1.03),
            ylim=(-0.03, 1.03),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.5, 1],
        )
        row[2].set(
            yticks=np.arange(4),
            yticklabels=labels,
            xlim=(0, 0.218),
            xticks=[0, 0.1, 0.2],
        )
        row[2].xaxis.set_major_formatter(PercentFormatter(1, 0))
        row[2].invert_yaxis()
        for i, a in enumerate(row):
            a.spines[["left", "top", "right"]].set_visible(False)
            a.spines["bottom"].set_color("#A9B6BE")
            a.tick_params(length=0, pad=4, labelsize=9)
            a.set_axisbelow(True)
            a.grid(axis="y" if i != 2 else "x", color="#DFE5E8")
    for a, title in zip(
        ax[0],
        ["Identity Brier score", "Observed continuation", "False continuation rate"],
    ):
        a.set_title(title, loc="left", size=12, pad=10, weight="bold")
    for a, title in zip(
        ax[1],
        [
            "Time lag (ms)",
            "Predicted probability at 160 ms",
            "At 50% sensitivity, 160 ms",
        ],
    ):
        a.set_xlabel(title, labelpad=8)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False
    )
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.82, bottom=0.115, wspace=0.47, hspace=0.32
    )
    fig.savefig(OUT / "persistence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(data):
    (OUT / "persistence.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    plot(data)


if __name__ == "__main__":
    save(run(Path(sys.argv[1])))
