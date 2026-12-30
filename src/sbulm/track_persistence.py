"""Trajectory-specific persistence with an analytic multi-horizon Brier loss."""

import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from . import policy_study as ps, cover_chain as cc


def decompose(g, q):
    t = g["time"]
    n = len(t)
    v = np.flatnonzero(q >= 0)
    if np.any(t[v] >= t[q[v]]) or len(np.unique(q[v])) != len(v):
        raise ValueError("Invalid cover")
    # Follow paths in parallel. The complete track is observed at inference.
    starts = np.ones(n, bool)
    starts[q[v]] = False
    cur = np.flatnonzero(starts)
    root = np.arange(n)
    depth = np.zeros(n, int)
    while len(cur):
        cur = cur[q[cur] >= 0]
        root[q[cur]] = root[cur]
        depth[q[cur]] = depth[cur] + 1
        cur = q[cur]
    order = np.lexsort((depth, root))
    inv = np.argsort(order)
    src = g["i"]
    use = q[src] == g["j"]
    if use.sum() != len(v):
        raise ValueError("Missing candidate")
    x = g["x"][use]
    feat = np.zeros((n, 9))
    feat[src[use]] = np.column_stack(
        [
            np.ones(len(x)),
            x[:, 1] * x[:, 2],
            x[:, 3],
            x[:, 7],
            x[:, 4].clip(-4, 4) / 4,
            x[:, 10],
            x[:, 15].clip(-2, 1),
            x[:, 16].clip(-2, 1),
            np.maximum(x[:, 5], x[:, 6]).clip(-3, 0),
        ]
    )
    length = np.bincount(root, minlength=n) - 1
    keep = length > 0
    sums = np.zeros_like(feat)
    np.add.at(sums, root, feat)
    means = sums / np.maximum(1, length[:, None])
    track = np.column_stack([means, np.log1p(length.clip(0, 16)) / 3])
    return dict(root=root, order=order, inv=inv, edge=feat, track=track, keep=keep)


def pairs(g, q, ids):
    d = decompose(g, q)
    lab = np.concatenate(ids)
    data = {}
    for h, b in zip(ps.LAGS, ps.trace(g["time"], q)):
        a = np.flatnonzero(b >= 0)
        if not len(a):
            continue
        y = (lab[a] >= 0) & (lab[a] == lab[b[a]])
        data[h] = (a, b[a], y)
    return d, data


def design(d, kind):
    e, x = d["edge"], d["track"]
    if kind == "constant":
        x = x[:, :1]
    if kind == "independent":
        x = x[:, :0]
    if kind == "length":
        x = x[:, [0, -1]]
    return e, x


def parameters(d, coef, kind):
    edge, track = design(d, kind)
    w = np.array(coef)
    eta = edge @ w[: edge.shape[1]]
    lock = expit(track @ w[edge.shape[1] :]) if track.shape[1] else np.zeros(len(edge))
    return eta, lock


def product(d, eta):
    # Prefix includes all outgoing log probabilities before a given node.
    v = -np.logaddexp(0, -eta[d["order"]])
    return np.r_[0, v.cumsum()[:-1]][d["inv"]]


def marginal(d, a, b, prefix, lock):
    if np.any(d["root"][a] != d["root"][b]):
        raise ValueError("Unrelated anchors")
    u = lock[d["root"][a]]
    return u + (1 - u) * np.exp(prefix[b] - prefix[a])


def draw(q, d, eta, lock, rng):
    persistent = rng.random(len(q)) < lock
    retain = persistent[d["root"]] | (rng.random(len(q)) < expit(eta))
    return np.where(retain, q, -1)


def objective(w, d, kind, data):
    edge, track = design(d, kind)
    eta, lock = parameters(d, w, kind)
    pre = product(d, eta)
    # Equal weight for each available demonstration horizon.
    loss = 0.0
    delta = np.zeros(len(edge))
    shared = np.zeros(len(edge))
    for a, b, y in data.values():
        r = d["root"][a]
        u = lock[r]
        p = np.exp(pre[b] - pre[a])
        err = u + (1 - u) * p - y
        loss += np.mean(err**2) / len(data)
        dz = 2 * err / len(err) / len(data)
        np.add.at(shared, r, dz * (1 - p) * u * (1 - u))
        delta[a] += dz * (1 - u) * p
        delta[b] -= dz * (1 - u) * p
    grad = np.cumsum(delta[d["order"]])[d["inv"]] * expit(-eta)
    g = np.r_[edge.T @ grad, track.T @ shared]
    return loss + 0.00015 * (w @ w), g + 0.0003 * w


def fit(d, data, kind):
    e, x = design(d, kind)
    init = np.zeros(e.shape[1] + x.shape[1])
    init[0] = 1.0
    result = minimize(
        objective,
        init,
        args=(d, kind, data),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "gtol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.tolist()


def cover(g, model, fn, solver):
    p = cc.Chain(g["i"], g["j"], fn).infer(g["x"] @ model["coef"])[1]
    return cc.decide(g, p, model["cut"], solver)


def calibrated_parameters(d, g, q, prior, fn):
    # Robustness check. Preserve the previous demo mixture as an intercept,
    # estimate the edge reliability externally and standardize track covariates
    # within the observed graph, with each outgoing link receiving equal weight.
    ref = prior["models"]
    a = cc.Chain(g["i"], g["j"], fn).infer(g["x"] @ ref["adaptive"]["coef"])[1]
    used = q[g["i"]] == g["j"]
    eta = np.zeros(len(q))
    eta[g["i"][used]] = logit(a[used].clip(1e-7, 1 - 1e-7))
    x = d["track"][:, 1:]
    sample = x[d["root"][q >= 0]]
    x = ((x - sample.mean(0)) / sample.std(0).clip(0.05)).clip(-3, 3)
    offset = logit(np.clip(ref["weight"], 0.001, 0.999))
    return x, offset, eta


def anchored(d, g, q, prior, fn):
    x, offset, eta = calibrated_parameters(d, g, q, prior, fn)
    return x, offset, product(d, eta)


def sample_tracks(g, prior, weights, fn, solver, draws=64, seed=118):
    """Sample exclusive subtracks with the fitted trajectory-specific gate.

    Pass the movie's entry from adaptive_policy.json as prior and
    track_persistence.json[movie]['models']['adapted'] as weights.
    """
    q = cover(g, prior["models"]["adaptive"], fn, solver)
    d = decompose(g, q)
    x, offset, eta = calibrated_parameters(d, g, q, prior, fn)
    lock = expit(offset + x @ weights)
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        yield draw(q, d, eta, lock, rng)


def adapt(d, data, x, offset, pre):
    def fun(w):
        val = 0.01 * (w @ w)
        v = np.zeros(len(x))
        lock = expit(offset + x @ w)
        for a, b, y in data.values():
            r = d["root"][a]
            p = np.exp(pre[b] - pre[a])
            u = lock[r]
            err = u + (1 - u) * p - y
            val += np.mean(err**2) / len(data)
            np.add.at(v, r, 2 * err * (1 - p) * u * (1 - u) / len(err) / len(data))
        return val, 0.02 * w + x.T @ v

    result = minimize(fun, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.tolist()


def evaluate(g, q, ids, models, seed, prior, fn):
    d, data = pairs(g, q, ids)
    out = {}
    for name in [k for k in models if k not in ("adapted", "size_only")] + ["shuffle"]:
        kind = name if name != "shuffle" else "track"
        eta, lock = parameters(d, models[kind], kind)
        if name == "shuffle":
            idx = d["keep"]
            lock[idx] = np.random.default_rng(seed).permutation(lock[idx])
        pre = product(d, eta)
        out[name] = {
            str(h): ps.bins(marginal(d, a, b, pre, lock), y).tolist()
            for h, (a, b, y) in data.items()
        }
    x, offset, pre = anchored(d, g, q, prior, fn)
    for kind in ("fixed", "adapted", "placebo", "same_length", "size_only"):
        lock = (
            expit(offset + x @ models["adapted"])
            if kind != "fixed"
            else np.full(len(x), expit(offset))
        )
        if kind == "size_only":
            lock = expit(offset + x[:, -1:] @ models["size_only"])
        if kind == "same_length":
            rng = np.random.default_rng(seed)
            counts = np.bincount(d["root"], minlength=len(x))
            for k in np.unique(counts[d["keep"]]):
                sel = counts == k
                lock[sel] = rng.permutation(lock[sel])
        if kind == "placebo":
            lock[d["keep"]] = np.random.default_rng(seed).permutation(lock[d["keep"]])
        out[kind] = {
            str(h): ps.bins(marginal(d, a, b, pre, lock), y).tolist()
            for h, (a, b, y) in data.items()
        }
    return out


def study(get, k, fn, solver, prior):
    def read(i):
        g, ids = get(i)
        return g, cover(g, prior["models"]["adaptive"], fn, solver), ids

    g, q, ids = read(-1)
    d, data = pairs(g, q, ids)
    models = {
        kind: fit(d, data, kind)
        for kind in ("independent", "constant", "length", "track")
    }
    models["adapted"] = adapt(d, data, *anchored(d, g, q, prior, fn))
    x, offset, pre = anchored(d, g, q, prior, fn)
    models["size_only"] = adapt(d, data, x[:, -1:], offset, pre)
    rows = [
        evaluate(*read(idx), models, 11800 + k * 10 + idx, prior, fn)
        for idx in range(4)
    ]
    agg = {}
    for name in rows[0]:
        agg[name] = {}
        for h in rows[0][name]:
            hist = np.sum([row[name][h] for row in rows], 0)
            result = ps.summarize(hist)
            old = prior["calibration"][h]
            if (
                result["n"] != old["n"]
                or abs(result["observed"] - old["observed"]) > 1e-9
            ):
                raise ValueError("Pair set changed")
            agg[name][h] = result
    return dict(models=models, blocks=rows, summary=agg)
