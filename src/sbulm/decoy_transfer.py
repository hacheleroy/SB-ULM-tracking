"""Unlabelled score calibration by delayed or shuffled fragment controls."""

import numpy as np
from scipy.special import expit, logit
from . import fragment_law as f, long_returns as lr
from .fragment_transfer import blocks


def mapping(real, decoy, null=None):
    """Monotone empirical Bayes estimate from real and null histograms."""

    # Half-logit bins. Anchor at most two pseudo-observations per bin.
    def hist(x):
        return np.bincount(
            np.rint(np.clip(x, -12, 12) * 2).astype(int) + 24, minlength=49
        )

    a = hist(real)
    b = hist(decoy) * len(real) / len(decoy)
    if null is None:
        # Match the number in the low-score half of the decoy distribution.
        low = np.cumsum(b) <= 0.5 * b.sum()
        null = np.clip((a[low].sum() + 1) / (b[low].sum() + 1), 0.5, 1.0)
    grid = np.arange(-24, 25) / 2
    mass = a + 2.0
    hit = a - null * b + 2 * expit(grid)
    # Pool adjacent violators, then clip to a proper probability.
    groups = []
    for i, (num, den) in enumerate(zip(hit, mass)):
        groups.append([i, num, den])
        while (
            len(groups) > 1
            and groups[-1][1] / groups[-1][2] < groups[-2][1] / groups[-2][2]
        ):
            _, u, v = groups.pop()
            groups[-1][1] += u
            groups[-1][2] += v
    p = np.empty(len(grid))
    for i, num, den in groups:
        p[i:] = num / den
    curve = logit(np.clip(p, 1.0e-5, 1 - 1.0e-5))
    return lambda x: np.interp(x, grid, curve), dict(
        null=null, n=len(real), decoys=len(decoy), curve=curve.tolist()
    )


def predict(g, s, threshold):
    p, stop = lr.beliefs(g.i, g.j, s, len(g.q))
    return p, stop, f.decide(g, p, threshold)


def run(root, prior):
    inp = {k: lr.u.prepare(root, int(k)) for k in prior}
    train = {
        k: [(g, n) for g, n, _, _ in blocks(root, int(k), d, True, inp[k])]
        for k, d in prior.items()
    }
    network = f.train(sum(train.values(), []), list(range(1, 22)))
    results = {}
    for k, d in prior.items():
        cfg, _, (movie, truth) = inp[k]
        raw, _, grid, r = lr.u.load(root / "challenge_data" / f"simu{k}")
        threshold = f.thresholds(train[k], network)[1]
        graphs = []
        for start in range(0, len(movie), 128):
            sl = slice(start, start + 128)
            args = movie[sl], raw[sl], grid, r, d["gate"]
            g = f.graph(*args)
            null = np.concatenate([network(f.graph(*args, shift=h)) for h in (37, -37)])
            graphs.append((g, network(g), null, sl))
        rows = {key: [] for key in ("frozen", "adapted", "conservative", "blend")}
        scores = []
        for t, (g, s, _, sl) in enumerate(graphs):
            # Calibration never sees the current block or any challenge IDs.
            others = [
                np.concatenate([row[j] for b, row in enumerate(graphs) if t != b])
                for j in (1, 2)
            ]
            fit, control = mapping(*others)
            upper, conservative = mapping(*others, null=1.0)
            proposals = {
                name: predict(g, x, threshold)
                for name, x in [
                    ("frozen", s),
                    ("adapted", fit(s)),
                    ("conservative", upper(s)),
                    ("blend", 0.5 * (s + upper(s))),
                ]
            }
            gt = truth[sl]
            ids = lr.u.observations(movie[sl], gt, r, False)[1]
            n = f.labels(g, ids, gt)
            stats = dict(control=control, conservative_curve=conservative)
            for name, (p, stop, q) in proposals.items():
                stats[name] = f.calibration(g, n, p, stop)
                rows[name].append(
                    lr.evaluate(
                        g.off, q, np.broadcast_to(d["prior"], (len(q), 3)), ids, gt
                    )
                )
            scores.append(stats)

        def reduce(records):
            return {
                name: r
                for name, r in lr.reduce_rows(records).items()
                if name in ("gap", "identity")
            }

        result = lr.include_all(
            dict(
                lengths=d["lengths"],
                summary={name: reduce(x) for name, x in rows.items()},
                blocks=[
                    {name: reduce([x[t]]) for name, x in rows.items()}
                    for t in range(len(scores))
                ],
            ),
            truth,
        )
        for name, row in result["summary"].items():
            a = [s[name] for s in scores]
            row["choice"] = {
                key: sum(x[key] for x in a) for key in ("tails", "positive", "expected")
            }
            for key in ("nll", "link_nll", "brier"):
                w = "positive" if key == "link_nll" else "tails"
                row["choice"][key] = np.average(
                    [x[key] for x in a], weights=[x[w] for x in a]
                )
        results[k] = dict(**result, calibration=scores, threshold=threshold)
    return results
