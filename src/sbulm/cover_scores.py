"""Proper joint scores, multi-link events and matched-budget controls."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from . import open_transport as ot, cover_process as cp


def lift(P, draws, rng):
    # Same greedy Birkhoff law as open_transport.draw_cover. Reuse the
    # decomposition for sorted uniforms, then restore the random draw order.
    n = len(P)
    M = np.block([[P, np.diag(1 - P.sum(1))], [np.diag(1 - P.sum(0)), P.T]])
    u = rng.random(draws)
    idx = u.argsort()
    out = np.empty((draws, n), int)
    total = 0.0
    cursor = 0
    for _ in range(M.size):
        i, j = linear_sum_assignment(-np.log(M.clip(min=1e-300)))
        mass = M[i, j].min()
        if mass <= 0:
            raise ValueError("Numerical decomposition failure")
        total += mass
        M[i, j] -= mass
        while cursor < draws and u[idx[cursor]] < total:
            out[idx[cursor]] = np.where(j[:n] < n, j[:n], -1)
            cursor += 1
        if cursor == draws:
            return out
    raise RuntimeError("Incomplete lift")


def kernel(q, y):
    """Unbiased squared kernel distance and categorical Brier U-statistics."""
    n = len(q)
    d = (q[:, None] != q[None, :]).mean(-1)
    truth = (q != y).mean(-1)

    def score(t):
        return (
            1
            - 2 * np.exp(-t * truth).mean()
            + (np.exp(-t * d).sum() - n) / (n * (n - 1))
        )

    bs = 2 * truth.mean() - d.sum() / (n * (n - 1))
    return dict(joint=score(2.0), sharp=score(5.0), brier=bs)


def hop(q):
    return np.where(q >= 0, np.take_along_axis(q, q, axis=-1), -1)


def evaluate(q, y):
    d = kernel(q, y)
    d["two"] = kernel(hop(q), hop(y))["brier"]
    counts = (q < 0).sum(1)
    d["count_mae"] = abs(counts.mean() - (y < 0).sum())
    d["count_sd"] = counts.std()
    d["diversity"] = len(np.unique(q, axis=0)) / len(q)
    return d


def baseline(rows, kind):
    import json
    from .bridge_transfer import OUT

    prior = json.loads((OUT / "gap_transfer.json").read_text())["fits"][kind]["weights"]
    model = ot.Potential("motion" if kind == "motion_nll" else "full")
    model.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float64) for k, v in prior.items()}
    )
    x, graph, _, off = ot.batch(rows)
    return ot.infer(model, x, graph, off)


def study(rows, experts, fit, seed, draws=32, compare=False, ampfit=None):
    rng = np.random.default_rng(seed)
    ref_rng = np.random.default_rng(seed + 3000)
    swap_rng = np.random.default_rng(seed + 5000)
    sums = {4: [], 8: []}
    refs = (
        {
            name: baseline(rows, key)
            for name, key in [("lift_motion", "motion_nll"), ("lift_iq", "nll")]
        }
        if compare
        else {}
    )
    for ix, (g, target, k) in enumerate(rows):
        y = target["next"]
        r = cp.gate(g, fit)
        pts = {name: cp.conditional(net, name, g, y) for name, net in experts.items()}
        pts.update(
            gate=(1 - r) * pts["motion"] + r * pts["joint"],
            fixed=0.5 * (pts["motion"] + pts["joint"]),
        )
        weights = [(0, r), (0, np.full_like(r, 0.5))]
        if ampfit is not None:
            a = cp.gate(g, ampfit)
            pts["phase"] = (1 - a) * pts["amplitude"] + a * pts["joint"]
            weights.append((3, a))
        q = cp.generate(g, experts, weights, draws, rng)
        record = {
            name: dict(
                **evaluate(z, y),
                nll=float(-np.log(p).mean()),
                cover_nll=float(-np.log(p).sum())
            )
            for (name, p), z in zip(pts.items(), q, strict=True)
        }
        for name, post in refs.items():
            record[name] = evaluate(lift(post[ix][0], draws, ref_rng), y)
        record["use"] = dict(mean=r.mean(), off=(r == 0).mean(), fragments=len(r))
        if ampfit is not None:
            record["phase_use"] = dict(mean=a.mean(), off=(a == 0).mean())
            if compare:
                record["dependence"] = paired(q[len(experts)], y, swap_rng)
                record["phase_dependence"] = paired(q[-1], y, swap_rng)
        sums[k].append(record)
    return {
        str(k): {
            name: {key: np.mean([r[name][key] for r in v]) for key in fields}
            for name, fields in v[0].items()
        }
        for k, v in sums.items()
    }


def counts(q):
    d, n = q.shape
    i, j = np.where(q >= 0)
    A = np.zeros((n, n), int)
    np.add.at(A, (j, q[i, j]), 1)
    return A


def reassemble(q):
    """Integer Birkhoff decomposition preserving every edge multiplicity."""
    d, n = q.shape
    A = counts(q)
    M = np.block([[A, np.diag(d - A.sum(1))], [np.diag(d - A.sum(0)), A.T]])
    result = []
    while len(result) < d:
        i, j = linear_sum_assignment(-np.log(M.clip(min=1.0e-100)))
        mass = M[i, j].min()
        if mass <= 0:
            raise ValueError("Invalid counts")
        M[i, j] -= mass
        result.extend([np.where(j[:n] < n, j[:n], -1)] * mass)
    z = np.stack(result)
    if not np.array_equal(A, counts(z)):
        raise AssertionError("Edge counts changed")
    return z


def paired(q, y, rng):
    # Score the three *empirical* distributions exactly (including diagonal).
    def empirical(z):
        d = (z[:, None] != z[None, :]).mean(-1)
        truth = (z != y).mean(-1)
        two = hop(z)
        return dict(
            joint=1 - 2 * np.exp(-2 * truth).mean() + np.exp(-2 * d).mean(),
            two=2 * (two != hop(y)).mean() - (two[:, None] != two[None, :]).mean(),
            diversity=len(np.unique(z, axis=0)) / len(z),
        )

    return {
        key + "_" + name: value
        for name, z in [
            ("direct", q),
            ("relift", reassemble(q)),
            ("shuffle", shuffle(q, rng)),
        ]
        for key, value in empirical(z).items()
    }


def shuffle(q, rng):
    """Swap alternating components of paired matchings, keeping all link counts."""
    z = q.copy()
    d, n = z.shape
    if d % 2:
        raise ValueError("Component control needs paired draws")
    row = np.arange(d // 2)[:, None]
    ids = np.broadcast_to(np.arange(n), (d // 2, n))
    for _ in range(6):
        a, b = rng.permutation(d).reshape(2, -1)
        u, v = z[a], z[b]

        # Separate copies of each fragment for tails and heads. Tails are
        # joined when they use the same head in opposite covers.
        def neighbors(x, y):
            inv = np.full((len(x), n + 1), -1)
            inv[row, x] = ids
            j = inv[row, y]
            return np.where((y < 0) | (j < 0), ids, j)

        left, right = neighbors(u, v), neighbors(v, u)
        group = ids
        for step in range(n):
            new = np.minimum(group, np.minimum(group[row, left], group[row, right]))
            if np.array_equal(new, group):
                break
            group = new
        swap = rng.random(ids.shape)[row, group] < 0.5
        z[a], z[b] = np.where(swap, v, u), np.where(swap, u, v)
    ordered = np.sort(z, axis=1)
    if np.any(
        (ordered[:, :-1] >= 0) & (np.diff(ordered, axis=1) == 0)
    ) or not np.array_equal(counts(q), counts(z)):
        raise AssertionError("Invalid component exchange")
    return z
