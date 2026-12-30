"""ULTRA-SR. Presence, missed detections and first-return trajectory bridges."""

from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .persistence import OUT, build, adjust, continuation_scores, summarize
from .ultra_sr import (
    observations,
    prepare,
    belief,
    frozen,
    compile_control,
    path_readout,
)

MAX_LAG = 4
NAMES = ("Plus6", "Adaptive", "Short", "Direct", "Hidden")


def first_event(ids, truth, t, horizon):
    """Labels only. Time to first subsequent peak of the same ID, with censoring."""
    u = ids[t]
    n = len(u)
    detected = np.stack(
        [np.isin(u, v) & (u >= 0) for v in ids[t + 1 : t + 1 + horizon]]
    )
    present = np.stack(
        [np.isin(u, a[:, 0]) & (u >= 0) for a in truth[t + 1 : t + 1 + horizon]]
    )
    if (detected & ~present).any():
        raise ValueError("inconsistent reference")
    when = np.where(detected.any(0), detected.argmax(0) + 1, 0)
    target = np.full(n, -1, int)
    for lag in range(1, len(detected) + 1):
        sel = when == lag
        v = ids[t + lag]
        perm = np.argsort(v)
        target[sel] = perm[np.searchsorted(v[perm], u[sel])]
    return when, target, present, detected


def temporal_fit(examples):
    # D, M1, M2+, A. Pool the tail of the time since last peak.
    counts = np.zeros((3, 3), int)
    risk = np.zeros(MAX_LAG)
    events = risk.copy()
    for frames, ids, gt in examples:
        for t in range(len(ids) - 1):
            when, _, present, hit = first_event(ids, gt, t, len(ids) - 1 - t)
            live = ids[t] >= 0
            for age, (inside, seen) in enumerate(zip(present, hit)):
                c = counts[min(age, 2)]
                c[0] += np.sum(live & seen)
                c[1] += np.sum(live & inside & ~seen)
                c[2] += np.sum(live & ~inside)
                live = live & inside & ~seen
                if age < MAX_LAG:
                    risk[age] += np.sum((ids[t] >= 0) & ((when == 0) | (when > age)))
                    events[age] += np.sum(when == age + 1)
    # Independent Beta(.5,.5) smoothing of presence and conditional visibility.
    d, m, a = counts.T
    survival = (d + m + 0.5) / (d + m + a + 1)
    detect = (d + 0.5) / (d + m + 1)
    hazard = (events + 0.5) / (risk + 1)
    q = hazard * np.r_[1, np.cumprod(1 - hazard)[:-1]]
    T = transition(survival, detect)
    return dict(
        counts=counts.tolist(),
        survival=survival.tolist(),
        detection=detect.tolist(),
        matrix=T.tolist(),
        Hidden=first_law(T).tolist(),
        Direct=q.tolist(),
        risk=risk.tolist(),
        events=events.tolist(),
    )


def transition(s, p):
    T = np.zeros((4, 4))
    for k in range(3):
        T[k, 0] = s[k] * p[k]
        T[k, min(k + 1, 2)] = s[k] * (1 - p[k])
        T[k, 3] = 1 - s[k]
    T[3, 3] = 1
    return T


def first_law(T, h=MAX_LAG):
    state = np.eye(4)[0]
    q = []
    for _ in range(h):
        state = state @ T
        q.append(state[0])
        state[0] = 0
    return np.array(q)


def forecast(T, h):
    state = np.linalg.matrix_power(T, h)[0]
    return np.array([state[0], state[1:3].sum(), state[3]])


def candidate(a, b, g):
    # Union of forward/backward nearest neighbours, symmetric in time.
    n, m = len(a), len(b)
    if n * m == 0:
        return np.array([], int), np.array([], int)

    def near(p, q):
        k = min(len(q), 10)
        d, j = cKDTree(q[:, :2]).query(p[:, :2], k=k, distance_upper_bound=g * 1.5)
        i = np.repeat(np.arange(len(p)), k)
        take = np.isfinite(d.ravel())
        return i[take], j.ravel()[take]

    i, j = near(a, b)
    y, x = near(b, a)
    ix = np.unique(np.r_[i * m + j, x * m + y])
    return ix // m, ix % m


def graph(frames, r):
    # Motion support only from outside the gap. Future observations are allowed.
    trees = [cKDTree(a[:, :2]) for a in frames]
    offsets = np.r_[0, np.cumsum(list(map(len, frames)))]
    rows = []
    for t, a in enumerate(frames):
        for g in range(1, min(MAX_LAG + 1, len(frames) - t)):
            b = frames[t + g]
            i, j = candidate(a, b, g)
            x = a[i, :2]
            y = b[j, :2]
            v = (y - x) / g
            speed = np.linalg.norm(v, axis=1)
            support = []
            for h, z in ((t - 1, x - v), (t + g + 1, y + v)):
                d = trees[h].query(z)[0] if 0 <= h < len(frames) else np.full(len(i), r)
                support.append(np.log1p(np.minimum(5, d / r)))
            lo, hi = np.sort(support, axis=0)
            sizes = np.sqrt((1 + np.bincount(i)[i]) * (1 + np.bincount(j)[j]))
            feat = np.column_stack(
                [
                    np.ones(len(i)),
                    np.log1p(speed / r),
                    speed,
                    lo,
                    hi,
                    5 * abs(a[i, 3] - b[j, 3]),
                    np.minimum(a[i, 2], b[j, 2]) / 2,
                    np.minimum(a[i, 3], b[j, 3]) * 2,
                    np.log(sizes),
                ]
            )
            rows.append((offsets[t] + i, offsets[t + g] + j, np.full(len(i), g), feat))
    return (offsets, *[np.concatenate(x) for x in zip(*rows)])


def logprior(lag, q, cap=MAX_LAG):
    # Odds against seeing no return through the fixed horizon. Apply the same
    # potentials at clip boundaries and truncate the graph there.
    q = np.asarray(q)
    return np.where(lag <= cap, np.log(q[lag - 1]) - np.log(1 - q[:cap].sum()), -np.inf)


def fit_motion(examples, r, law):
    # Conditional row and column likelihood given all other assigned edges.
    records = []
    for frames, ids, truth in examples:
        offsets, i, j, g, x = graph(frames, r)
        target = np.full(offsets[-1], -1)
        for t in range(len(frames) - 1):
            lag, dest, _, _ = first_event(ids, truth, t, MAX_LAG)
            u = np.flatnonzero(lag > 0)
            target[offsets[t] + u] = offsets[t + lag[u]] + dest[u]
        good = target[i] == j
        z = logprior(g, law)
        for a, b in [(i, j), (j, i)]:
            use = good | ~np.isin(b, b[good])
            records.append((a[use], good[use], z[use], x[use]))

    def cost(theta):
        grad = theta.copy()
        value = 0.5 * theta @ theta
        for a, y, z, x in records:
            logits = z + x @ theta
            w = np.exp(logits)
            den = 1 + np.bincount(a, w)
            value += np.log(den).sum() - logits[y].sum()
            grad += x.T @ (w / den[a] - y)
        return value, grad

    opt = minimize(
        cost,
        np.zeros(9),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-12, 12)] + [(-12, 0)] * 5 + [(0, 12), (0, 12), (-12, 0)],
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def fit(dev, r):
    frames, ids, _ = observations(*dev, r, False)
    examples = [(frames[k::2], ids[k::2], dev[1][k::2]) for k in (0, 1)]
    law = temporal_fit(examples)
    law["motion"] = fit_motion(examples, r, law["Direct"]).tolist()
    return law


def scores(frames, r, law, prev):
    offsets, i, j, s, x = build(frames, r, np.array(prev["base"]))
    for name in ("Plus6", "Adaptive"):
        yield name, offsets, i, j, adjust(s, x, prev["params"][name])
    offsets, i, j, g, x = graph(frames, r)
    base = x @ np.array(law["motion"])
    for name in ("Short", "Direct", "Hidden"):
        mask = g <= 2 if name == "Short" else np.ones(len(g), bool)
        q = law["Direct" if name == "Direct" else "Hidden"]
        yield name, offsets, i[mask], j[mask], base[mask] + logprior(g[mask], q)


def propagate(A, offsets, start, lag):
    slices = [slice(l, h) for l, h in zip(offsets, offsets[1:])]
    end = start + lag
    path = {}
    for t in range(end - 1, start - 1, -1):
        p = np.zeros((offsets[t + 1] - offsets[t], offsets[end + 1] - offsets[end]))
        for j in range(t + 1, min(t + MAX_LAG, end) + 1):
            link = A[slices[t], slices[j]]
            if link.nnz:
                p += link.toarray() if j == end else link @ path[j]
        path[t] = p
    return path[start]


def gap_audit(A, offsets, ids, gt):
    # At most one proposal for a gap per matched source, ranked by its
    # unconditional BP edge mass. Include sources with no later observation.
    records = []
    for t in range(len(ids) - MAX_LAG):
        when, target, inside, seen = first_event(ids, gt, t, MAX_LAG)
        u = np.flatnonzero(ids[t] >= 0)
        left = offsets[t + 2]
        row = A[offsets[t] + u, left : offsets[t + MAX_LAG + 1]]
        y = when[u]
        actual = np.where(y >= 2, offsets[t + y] + target[u] - left, -1)
        if row.shape[1]:
            pred = np.asarray(row.argmax(axis=1)).ravel()
            prob = np.asarray(row.max(axis=1).toarray()).ravel()
            mass = (
                np.asarray(row[np.arange(len(u)), np.maximum(0, actual)]).ravel()
                if len(u)
                else np.array([])
            )
        else:
            pred = np.full(len(u), -1)
            prob = mass = np.zeros(len(u))
        correct = (y >= 2) & (pred == actual) & (prob > 0)
        mass = np.where(y >= 2, mass, 0.0)
        records.append(np.column_stack([y, prob, correct, mass, inside[-1, u]]))
    return np.vstack(records)


def gap_report(records):
    lag, p, hit, mass, inside = records.T
    gap = lag >= 2
    n = int(gap.sum())
    # Group exact ties. A zero score never produces a proposal.
    order = np.argsort(-p, kind="stable")
    order = order[p[order] > 0]
    ap = 0.0
    if len(order):
        last = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
        pos = np.cumsum(hit[order])[last]
        ap = float((np.diff(np.r_[0, pos]) * pos / (last + 1)).sum() / max(1, n))
    take = p > 0.5

    def describe(mask):
        return dict(
            n=int(mask.sum()),
            rank1=int(hit[mask].sum()),
            mass=float(mass[mask].sum()),
            calls=int(take[mask].sum()),
            correct=int(hit[mask & take].sum()),
        )

    return dict(
        sources=len(p),
        gaps=n,
        ap=ap,
        top1=float(hit.sum() / max(n, 1)),
        true_mass=float(mass.sum() / max(n, 1)),
        calls=int(take.sum()),
        correct=int(hit[take].sum()),
        false=int(take.sum() - hit[take].sum()),
        by_lag={str(k): describe(lag == k) for k in range(MAX_LAG + 1)},
        absent=describe((lag == 0) & (inside == 0)),
    )


def state_audit(ids, gt, law):
    # Forecast from one known detection. No future measurements enter the prediction.
    T = np.array(law["matrix"])
    rows = []
    for h in (1, 4, 8):
        counts = np.zeros(3, int)
        for t in range(len(ids) - h):
            valid = ids[t][ids[t] >= 0]
            seen = int(np.isin(valid, ids[t + h]).sum())
            inside = int(np.isin(valid, gt[t + h][:, 0]).sum())
            counts += [seen, inside - seen, len(valid) - inside]
        rows.append(dict(lag=h, observed=counts.tolist(), prob=forecast(T, h).tolist()))
    return rows


def movies(frames, ids, gt, r, law, prev):
    gaps = {name: [] for name in NAMES}
    endpoints = {name: [] for name in NAMES}
    for start in range(0, len(ids), 10):
        seg = frames[start : start + 10]
        for name, offsets, i, j, s in scores(seg, r, law, prev):
            n = int(offsets[-1])
            A = csr_matrix((belief(i, j, np.exp(s)), (i, j)), shape=(n, n))
            gaps[name].append(
                gap_audit(A, offsets, ids[start : start + 10], gt[start : start + 10])
            )
            endpoints[name].append(
                sum(
                    continuation_scores(
                        propagate(A, offsets, t, 8), ids[start + t], ids[start + t + 8]
                    )
                    for t in (0, 1)
                )
            )

    def report(name, l, h):
        return dict(
            gap=gap_report(np.vstack(gaps[name][l:h])),
            identity=summarize(np.sum(endpoints[name][l:h], axis=0)),
        )

    return {
        name: dict(
            **report(name, 0, len(gaps[name])),
            blocks=[report(name, l, l + 5) for l in range(0, len(gaps[name]), 5)],
        )
        for name in NAMES
    }


def sampled_tiles(frames, ids, r, law, k, model, fn):
    reference = json.loads((OUT / "persistence.json").read_text())[f"simu{k}"]["tiles"][
        "rows"
    ]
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
        offsets, i, j, g, x = graph(seg, r)
        base = x @ np.array(law["motion"])
        for tile in np.argsort(-count, kind="stable")[:2]:
            ref = reference[len(rows)]
            assert ref["start"] == start and ref["cell"] == cell[tile].tolist()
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
            row = {
                tag: ref[tag]
                for tag in ("cell", "start", "positive", "Adaptive", "Plus6")
            }
            assert row["positive"] == int(y.sum())
            for name in ("Direct", "Hidden"):
                z = np.full((n, n + 1), -np.inf)
                z[:, -1] = 0
                z[ix[i[valid]], ix[j[valid]]] = base[valid] + logprior(
                    g[valid], law[name]
                )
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
            for name in ("Plus6", "Adaptive", "Direct", "Hidden")
        }

    top = max(rows, key=lambda a: a["positive"])
    return dict(
        rows=rows,
        all=score(rows),
        omit_largest=score([w for w in rows if w is not top]),
    )


def bridge_kernel(g):
    t = np.arange(1, g, dtype=float)
    return np.minimum.outer(t, t) - np.outer(t, t) / g


def bridge_mean(x, y, g):
    a = np.arange(1, g)[:, None] / g
    return (1 - a) * np.asarray(x) + a * np.asarray(y)


def draw_bridge(x, y, g, cov, rng, draws=1):
    """Joint spatial draws conditional on one association in a sampled cover."""
    mean = bridge_mean(x, y, g)
    if g == 1:
        return np.empty((draws, 0, 2))
    eps = rng.standard_normal((draws, g - 1, 2))
    return mean + np.linalg.cholesky(bridge_kernel(g)) @ eps @ np.linalg.cholesky(cov).T


def residuals(frames, ids, gt):
    # Conditional diagnostic. Only real misses bracketed by the correct endpoints.
    delta = {g: [] for g in range(2, MAX_LAG + 1)}
    sorted_gt = [a[np.argsort(a[:, 0])] for a in gt]
    for t in range(len(ids) - 2):
        when, target, present, _ = first_event(ids, gt, t, MAX_LAG)
        for g in range(2, min(MAX_LAG + 1, len(ids) - t)):
            src = np.flatnonzero((when == g) & present[:g].all(0))
            if not len(src):
                continue
            key = ids[t][src]
            mid = np.stack(
                [
                    a[np.searchsorted(a[:, 0], key), 1:]
                    for a in sorted_gt[t + 1 : t + g]
                ],
                1,
            )
            mean = bridge_mean(
                frames[t][src, None, :2], frames[t + g][target[src], None, :2], g
            )
            delta[g].append(mid - mean)
    return {g: np.concatenate(a) for g, a in delta.items() if a}


def diagnostics(dev, frames, ids, gt, r, law):
    f, u, _ = observations(*dev, r, False)
    scatter = np.zeros((2, 2))
    count = 0
    for start in range(2):
        for g, x in residuals(f[start::2], u[start::2], dev[1][start::2]).items():
            w = np.linalg.solve(np.linalg.cholesky(bridge_kernel(g)), x).reshape(-1, 2)
            scatter += w.T @ w
            count += len(w)
    cov = scatter / count
    rows = {}
    for g, delta in residuals(frames, ids, gt).items():
        error = np.linalg.norm(delta, axis=2)
        standardized = delta / np.sqrt(bridge_kernel(g).diagonal()[None, :, None])
        d2 = np.sum((standardized @ np.linalg.inv(cov)) * standardized, axis=2)
        rows[str(g)] = dict(
            paths=len(error),
            points=error.size,
            rmse_um=float(1000 * np.sqrt(np.mean(error**2))),
            median_um=float(1000 * np.median(error)),
            coverage90=float(np.mean(d2 <= -2 * np.log(0.1))),
        )
    T = np.array(law["matrix"])
    state = np.eye(4)[0]
    nohit = []
    for h in range(1, 9):
        state = state @ T
        state[0] = 0
        state /= state.sum()
        if h not in (1, 2, 4, 8):
            continue
        missed = total = 0
        for t in range(len(ids) - h):
            valid = ids[t][ids[t] >= 0]
            still = valid[~np.isin(valid, np.concatenate(ids[t + 1 : t + h + 1]))]
            total += len(still)
            missed += int(np.isin(still, gt[t + h][:, 0]).sum())
        nohit.append(
            dict(
                lag=h,
                total=total,
                present=missed,
                predicted=float(1 - state[3]),
                observed=missed / total,
            )
        )
    return dict(
        training_points=count, covariance=cov.tolist(), conditional=rows, no_hit=nohit
    )


def equivalent_chains(T):
    """Two distinct latent chains with the same entire renewal law.

    Initial detections reset the process to D. The first-hit masses are
    d, a, b, b*rho, ... . Vary the split between an immediate miss and exit.
    """
    d, a, b = first_law(T, 3)
    rho = T[2, 2]

    def alternative(m):
        p = a / m
        q = b / (m - a)
        return np.array(
            [
                [d, m, 0, 1 - d - m],
                [p, 0, 1 - p, 0],
                [q, 0, rho, 1 - q - rho],
                [0, 0, 0, 1.0],
            ]
        )

    return alternative(a + b / (1 - rho)), alternative(1 - d)


def identifiability(law):
    T = np.array(law["matrix"])
    left, right = equivalent_chains(T)
    ref = first_law(T, 64)

    def audit(M):
        if M.min() < -1e-10 or not np.allclose(M.sum(1), 1):
            raise ValueError("invalid transition matrix")
        residual = float(np.max(np.abs(first_law(M, 64) - ref)))
        if residual > 1e-10:
            raise ValueError("different observations")
        return dict(
            matrix=M.tolist(),
            max_error=residual,
            present=[float(1 - forecast(M, h)[2]) for h in (1, 4, 8)],
            after_one_miss=float(M[0, 1] / (1 - M[0, 0])),
        )

    return dict(early=audit(left), late=audit(right), fitted=audit(T))


def draw_paths(frames, r, law, cov, model, seed, draws=16):
    """Sample a small clip or crop. Augment each skipped edge with hidden positions.

    Finite block-MH chains can be biased. No extrapolation after the last peak.
    """
    import torch
    from .budget_control import context, predict, transport

    rng = np.random.default_rng(seed)
    offsets, i, j, g, x = graph(frames, r)
    n = int(offsets[-1])
    times = np.repeat(np.arange(len(frames)), list(map(len, frames)))
    xy = np.vstack(frames)[:, :2]
    z = np.full((n, n + 1), -np.inf)
    z[:, -1] = 0
    z[i, j] = x @ np.array(law["motion"]) + logprior(g, law["Hidden"])
    d, h = context(z, times)
    with torch.no_grad():
        init = d[1] + predict(model, d[2], 0).numpy()
        kernel = d[1] + predict(model, h, 1).numpy()
    s, _ = transport(d, init, np.full((draws, n), n), n, rng, False)
    for _ in range(4):
        s, _ = transport(d, kernel, s, 8, rng)
    for child in s:
        mid = {}
        for a, b in enumerate(child):
            if b < n and times[b] > times[a] + 1:
                mid[a] = draw_bridge(xy[a], xy[b], times[b] - times[a], cov, rng)[0]
        yield child, mid


def run(root):
    import torch

    torch.set_num_threads(1)
    model = frozen()
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        fn = compile_control(tmp)
        for k in (1, 2):
            key = f"simu{k}"
            cfg, dev, test = prepare(root, k)
            r = cfg["r"]
            law = fit(dev, r)
            prev = json.loads((OUT / "persistence.json").read_text())[key]["fit"]
            f, ids, _ = observations(*test, r, False)
            gt = test[1]
            result[key] = dict(
                law=law,
                states=state_audit(ids, gt, law),
                results=movies(f, ids, gt, r, law, prev),
                tiles=sampled_tiles(f, ids, r, law, k, model, fn),
                bridge=diagnostics(dev, f, ids, gt, r, law),
                equivalence=identifiability(law),
            )
            print(k, result[key]["tiles"]["all"], flush=True)
    return result


def plot(data):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(2, 3, figsize=(11.6, 5.9))
    colors = ["#A24D16", "#7660A2", "#657789", "#3373A7", "#007364"]
    labels = ["Fixed +6", "Adaptive", "One miss", "Direct", "Hidden"]
    for k, row in enumerate(ax):
        r = data[f"simu{k+1}"]
        a = r["bridge"]["no_hit"]
        for field, label, c in [
            ("observed", "Reference", "#222F3E"),
            ("predicted", "Model", colors[-1]),
        ]:
            row[0].plot(
                [20 * d["lag"] for d in a],
                [d[field] for d in a],
                "-o",
                color=c,
                label=label,
                lw=2,
                ms=5,
            )
        row[0].set(xticks=[20, 40, 80, 160], ylim=(0, 1.05), yticks=[0, 0.5, 1])
        row[0].set_ylabel(["2.84 MHz", "7.24 MHz"][k], weight="bold", labelpad=5)
        for idx, name in enumerate(NAMES):
            gap = r["results"][name]["gap"]
            for col, key, step in [(1, "top1", 0.012), (2, "ap", 0.002)]:
                val = gap[key]
                row[col].barh(idx, val, color=colors[idx], height=0.62)
                row[col].text(
                    val + step,
                    idx,
                    f"{100*val:.1f}%" if col == 1 else f"{val:.3f}",
                    va="center",
                    fontsize=9,
                )
        row[1].set(
            xlim=(0, 0.76), xticks=[0, 0.25, 0.5], yticks=range(5), yticklabels=labels
        )
        row[2].set(
            xlim=(0, 0.14), xticks=[0, 0.05, 0.1], yticks=range(5), yticklabels=labels
        )
        for idx, panel in enumerate(row):
            if idx:
                panel.invert_yaxis()
            if idx < 2:
                (
                    panel.yaxis.set_major_formatter(PercentFormatter(1, 0))
                    if not idx
                    else panel.xaxis.set_major_formatter(PercentFormatter(1, 0))
                )
            panel.tick_params(length=0, pad=4, labelsize=9)
            panel.spines[["left", "top", "right"]].set_visible(False)
            panel.spines["bottom"].set_color("#A9B6BE")
            panel.set_axisbelow(True)
            panel.grid(axis="x" if idx else "y", color="#DFE5E8")
    ax[0, 0].legend(frameon=False, loc="lower left", fontsize=9)
    for p, label in zip(
        ax[0],
        ["Still present after misses", "Correct first choice", "Average precision"],
    ):
        p.set_title(label, loc="left", size=12, weight="bold", pad=10)
    for p, label in zip(
        ax[1],
        [
            "Time without a detection (ms)",
            "Among true reappearances",
            "All matched sources",
        ],
    ):
        p.set_xlabel(label, labelpad=7)
    fig.subplots_adjust(
        left=0.085, right=0.98, bottom=0.115, top=0.915, wspace=0.55, hspace=0.30
    )
    fig.savefig(OUT / "visibility.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save(data):
    (OUT / "visibility.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    plot(data)


if __name__ == "__main__":
    save(run(Path(sys.argv[1])))
