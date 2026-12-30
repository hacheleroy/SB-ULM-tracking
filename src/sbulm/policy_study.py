"""Two-proposal path-cover policies, posterior sampling and conditional bridges."""

import json, sys, tempfile
from time import process_time
from pathlib import Path
import numpy as np
from .cover_chain import rev, Chain, compile_chain, candidates, fit, first, decide, tune

LAGS = (1, 4, 8, 16, 32, 64)


def trace(time, q):
    dest = np.arange(len(q))
    for step in range(1, 65):
        ix = np.flatnonzero((dest >= 0) & (time[dest] < time + step))
        dest[ix] = q[dest[ix]]
        if step in LAGS:
            yield np.where((dest >= 0) & (time[dest] == time + step), dest, -1)


def bins(p, y):
    b = np.minimum(9, (10 * p).astype(int))
    return np.stack(
        [
            np.bincount(b, weights=w, minlength=10)
            for w in (np.ones(len(p)), p, y, (p - y) ** 2)
        ]
    )


def summarize(hist):
    count, conf, hit, se = hist
    n = count.sum()
    return dict(
        n=int(n),
        pred=conf.sum() / n,
        observed=hit.sum() / n,
        brier=se.sum() / n,
        ece=abs(conf - hit).sum() / n,
        hist=hist.tolist(),
    )


def sample_covers(g, z):
    i, j = g["i"], g["j"]
    n = len(g["time"])
    for row in z:
        q = np.full(n, -1)
        q[i[row]] = j[row]
        if (q >= 0).sum() != row.sum() or np.bincount(j[row]).max(initial=0) > 1:
            raise AssertionError("Not a matching")
        yield q


def bridge(g, z, start, end):
    """Rejection draws from the joint law conditioned on a selected ID pair.
    Each draw returns the whole matching and the connecting detection path.
    """
    t = g["time"]
    if t[start] >= t[end]:
        raise ValueError("Anchors must be ordered")
    for q in sample_covers(g, z):
        path = [start]
        while t[path[-1]] < t[end] and q[path[-1]] >= 0:
            path.append(q[path[-1]])
        if path[-1] == end:
            yield q, path


def persistent_draws(g, z, chosen, weight, seed):
    """Shared block-level mixture. Preserve the full decoder or draw the CRF."""
    mask = np.random.default_rng(seed).random(len(z)) < weight
    out = z.copy()
    out[mask] = chosen[g["i"]] == g["j"]
    return out


def weight_fit(dev, beta, cut, fn, solver):
    g, ids, _ = dev
    _, p, z = Chain(g["i"], g["j"], fn).infer(g["x"] @ beta, 256, 1999)
    chosen = decide(g, p, cut, solver)
    t = g["time"]
    labels = np.concatenate(ids)
    ref = list(trace(t, chosen))[:4]
    counts = np.zeros((4, len(t)))
    for q in sample_covers(g, z):
        for idx, d in zip(range(4), trace(t, q)):
            counts[idx] += d == ref[idx]
    a = b = 0.0
    rates = []
    for d, m in zip(ref, counts / len(z)):
        use = d >= 0
        y = (labels[use] >= 0) & (labels[use] == labels[d[use]])
        rates.append(float((y.sum() + 0.5) / (len(y) + 1)))
        if use.any():
            a += np.mean((y - m[use]) * (1 - m[use]))
            b += np.mean((1 - m[use]) ** 2)
    return float(np.clip(a / max(b, 1e-9), 0.0, 1.0)), rates


def assess(item, beta, cut, common, fn, solver, seed, weight, rates, draws=64):
    g, ids, truth = item
    i, j, t = g["i"], g["j"], g["time"]
    begin = process_time()
    model = Chain(i, j, fn)
    score = g["x"] @ beta
    logz, p, _ = model.infer(score)
    chosen = decide(g, p, cut, solver)
    decode = process_time() - begin
    begin = process_time()
    _, _, z = model.infer(score, draws, seed)
    sample_time = process_time() - begin
    constant = model.infer(g["x"][:, :3] @ common[0])[1]
    methods = dict(
        physical=g["physical"],
        revision=g["revision"],
        adaptive=chosen,
        source=decide(g, constant, common[1], solver),
        coverage=decide(g, p, 0.0, solver),
        balanced=decide(g, p, 0.25, solver),
    )
    stats = {key: rev.metrics(g, q, ids, truth) for key, q in methods.items()}
    # Pair events are fixed by the adaptive decoder before any reference IDs.
    ref = list(trace(t, chosen))
    count = [np.zeros(len(t), int) for x in ref]
    first_mid = np.full(len(t), -2)
    varied = np.zeros(len(t), bool)
    for q in sample_covers(g, z):
        for idx, d in enumerate(trace(t, q)):
            ok = (d >= 0) & (d == ref[idx])
            count[idx] += ok
            if LAGS[idx] == 4:
                mid = d
            if LAGS[idx] == 8:
                varied |= ok & (first_mid != -2) & (first_mid != mid)
                first_mid[ok] = mid[ok]
    labs = np.concatenate(ids)
    curves = {}
    for h, d, v in zip(LAGS, ref, count):
        sel = d >= 0
        hit = (labs[sel] >= 0) & (labs[sel] == labs[d[sel]])
        freq = v[sel] / draws
        curves["demo" + str(h)] = bins(
            np.full_like(freq, rates[min(LAGS.index(h), 3)]), hit
        ).tolist()
        curves[str(h)] = bins(freq, hit).tolist()
        curves["mix" + str(h)] = bins(weight + (1 - weight) * freq, hit).tolist()
        curves["point" + str(h)] = bins(np.ones_like(freq), hit).tolist()
    y = first(ids)
    hit = y[i] == j
    diff = g["physical"] != g["revision"]
    # A shared stop is held fixed automatically. Alternatives include a new stop.
    choices = [
        int(np.sum(diff & (chosen == a))) for a in (g["physical"], g["revision"])
    ]
    idx = np.flatnonzero(diff)
    labels = chosen[idx] == y[idx]
    src = g["physical"][idx] == y[idx]
    alt = g["revision"][idx] == y[idx]
    # Use exact probabilities for the first-return target, including a stop.
    prob = 1 - np.bincount(i, p, minlength=len(t))
    use = chosen[i] == j
    prob[i[use]] = p[use]
    return dict(
        stats=stats,
        pairs=curves,
        comparisons=[
            len(idx),
            *choices,
            int(src.sum()),
            int(alt.sum()),
            int(labels.sum()),
        ],
        support=[int(hit.sum()), int((y >= 0).sum())],
        edge=bins(p, hit).tolist(),
        decision=bins(prob[idx], labels).tolist(),
        draws=draws,
        entropy=float(logz - p @ score),
        time=[decode, sample_time],
        diversity=[
            int((ref[2] >= 0).sum()),
            int((count[2] >= 2).sum()),
            int(varied.sum()),
        ],
    )


def study(get, fn, solver, k):
    dev = get(-1)
    results = {}
    for key, width in [("source", 3), ("adaptive", dev[0]["x"].shape[1])]:
        data = [(dict(dev[0], x=dev[0]["x"][:, :width]), *dev[1:])]
        coef = fit(data, fn)
        cut, trials = tune(data, coef, fn, solver)
        results[key] = dict(coef=coef.tolist(), cut=cut, trials=trials)
    results["weight"], results["rates"] = weight_fit(dev, coef, cut, fn, solver)
    blocks = [
        assess(
            get(i),
            coef,
            cut,
            (results["source"]["coef"], results["source"]["cut"]),
            fn,
            solver,
            11500 + k * 10 + i,
            results["weight"],
            results["rates"],
        )
        for i in range(4)
    ]
    metrics = {
        name: rev.combine([v["stats"][name] for v in blocks])
        for name in blocks[0]["stats"]
    }
    pooled = {
        key: np.sum([v[key] for v in blocks], 0).tolist()
        for key in ["diversity", "comparisons", "time", "support", "entropy"]
    }
    cal = {
        key: summarize(np.sum([v[key] for v in blocks], 0))
        for key in ("edge", "decision")
    }
    for h in blocks[0]["pairs"]:
        cal[str(h)] = summarize(np.sum([v["pairs"][str(h)] for v in blocks], 0))
    return dict(
        models=results, blocks=blocks, metrics=metrics, pooled=pooled, calibration=cal
    )


def run(root, fn, solver, k):
    cfg, dev, test = rev.lr.u.prepare(root, k)
    prior = json.loads((rev.OUT / "bridge_transfer.json").read_text())["long"][str(k)]
    pars = json.loads((rev.OUT / "adjacent_revision.json").read_text())[str(k)]["demo"][
        1
    ]
    r = cfg["r"]
    net = rev.lr.train(dev, r, False)

    def get(idx):
        a, b = dev if idx < 0 else test
        sl = slice(None) if idx < 0 else slice(idx * 128, (idx + 1) * 128)
        g = rev.build(a[sl], r, net, prior)
        return (
            candidates(g, pars, solver),
            rev.lr.u.observations(a[sl], b[sl], r, False)[1],
            b[sl],
        )

    return study(get, fn, solver, k)


def main(root):
    rev.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        fn, solver = compile_chain(d), rev.mc.compile_solver(d)
        result = {str(k): run(root, fn, solver, k) for k in (1, 2)}
    (rev.OUT / "adaptive_policy.json").write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
