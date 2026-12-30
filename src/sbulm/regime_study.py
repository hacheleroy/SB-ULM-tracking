"""Cross-fitted lifetime inference and competing complex-IQ link likelihoods."""

import numpy as np
from . import contrast_echo as ce, renewal as rn, utility_cover as uc

MODES = ("faint", "quarter", "half", "three", "turnover", "switch", "scramble")
KINDS = ("endpoint", "raw", "innovation", "full")


def prep(rows, bank, nets):
    offsets, stats = rn.corrections(rows, bank)
    result = []
    for (g, y, k), d in zip(rows, offsets):
        scores = {kind: ce.score(nets[kind], g, kind) for kind in KINDS}
        scores["shuffled"] = ce.score(nets["full"], g, "shuffled")
        result.append(
            (
                g["i"],
                g["j"],
                y["next"],
                k,
                uc.count_features(g),
                scores,
                d,
                g["acoustic"],
                g["h"],
            )
        )
    return result, stats


def ranking(i, j, y, s):
    # Conditional log score over alternatives, restricted to tails with
    # an actual continuation and >=2 candidates. Stops are tested separately.
    hit = y[i] == j
    eligible = np.bincount(i, minlength=len(y)) >= 2
    mask = hit & eligible[i]
    den = np.bincount(i, weights=np.exp(s), minlength=len(y))
    return float((np.log(den[i[mask]]) - s[mask]).sum()), int(mask.sum())


def tune(dev):
    # Select common perturbation temperature, cost and life correction using
    # only mouse 12. The same readout is then used for all acoustic controls.
    grid = []
    for factor in (0.7, 1.3, 2.0):
        for shift in (0.0, 2.0, 4.0):
            for power in (0.0, 0.5, 1.0):
                vals = []
                for idx, r in enumerate(dev):
                    i, j, y, _, f, s, d = r[:7]
                    q = uc.sample(
                        r,
                        factor * (s["full"] + shift + power * d),
                        np.zeros_like(f),
                        0.0,
                        111000 + idx,
                        8,
                    )
                    val = uc.measure(q, y)
                    vals.append([val["joint"], val["two"], val["count_mae"]])
                a, b, c = np.mean(vals, 0)
                grid.append(
                    dict(
                        factor=factor,
                        shift=shift,
                        power=power,
                        objective=a + b + 0.1 * c,
                        joint=a,
                        two=b,
                        mae=c,
                    )
                )
    return grid


def evaluate(rows, grid, code):
    best = min(grid, key=lambda v: v["objective"])
    factor, shift, power = [best[k] for k in ("factor", "shift", "power")]
    vals = []
    for idx, r in enumerate(rows):
        i, j, y, k, f, scores, d = r[:7]
        terms = {key: s + power * d for key, s in scores.items()}
        terms.update(fixed=scores["full"], renewal=scores["full"] + d)
        record = {}
        for key, s in terms.items():
            utility = factor * (s + shift)
            q = uc.sample(
                r, utility, np.zeros_like(f), 0.0, 1110000 + 1000 * code + idx
            )
            nll, n = ranking(i, j, y, s)
            record[key] = dict(**uc.measure(q, y), loss=nll, eligible=n)
        vals.append(record)
    result = {}
    for name in vals[0]:
        z = {k: np.mean([v[name][k] for v in vals]) for k in vals[0][name]}
        z["nll"] = z.pop("loss") / z["eligible"]
        z["eligible"] = int(sum(v[name]["eligible"] for v in vals))
        result[name] = z
    return result


def likelihood_fit(training):
    # Freeze the endpoint model. Learn a log likelihood ratio relative to
    # its conditional choices by exponential tilting, using only mouse 12.
    from scipy.optimize import minimize

    offsets = np.cumsum([0] + [len(r[2]) for r in training])
    i = np.concatenate([r[0] + z for r, z in zip(training, offsets)])
    hit = np.concatenate([r[2][r[0]] == r[1] for r in training])
    base = np.concatenate([r[5]["endpoint"] + r[6] for r in training])
    raw = np.vstack([r[7] for r in training])
    ok = np.bincount(i[hit], minlength=offsets[-1])[i] > 0
    # Positive tails with a real continuation. Ignore stop prevalence.
    scales = raw.std(0).clip(0.05)
    result = {}
    for key, d in [("temperature", 0), ("innovation", 10), ("all", 20)]:
        X = np.column_stack([base, raw[:, :d] / scales[:d]])[ok]
        b = base[ok]
        group = i[ok]
        target = hit[ok].astype(float)

        def objective(w):
            z = b + X @ w
            m = np.full(offsets[-1], -np.inf)
            np.maximum.at(m, group, z)
            v = np.exp(z - m[group])
            den = np.bincount(group, v, minlength=len(m))[group]
            loss = target @ (np.log(den) - z + m[group])
            return loss + 10 * w @ w, X.T @ (v / den - target) + 20 * w

        opt = minimize(
            objective,
            np.zeros(X.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        w = opt.x
        result[key] = np.r_[1 + w[0], w[1:] / scales[:d]]
    return result


def tilted(rows, weights, grid, code):
    best = min(grid, key=lambda t: t["objective"])
    out = {}
    for name, coef in weights.items():
        for scramble in ([False, True] if len(coef) > 1 else [False]):
            loss = n = 0
            stats = []
            for idx, r in enumerate(rows):
                i, j, y, _, f, s, d, raw, lag = r
                x = raw[:, : len(coef) - 1].copy()
                if scramble:
                    rng = np.random.default_rng(114000 + idx)
                    for h in np.unique(lag):
                        mask = lag == h
                        x[mask] = rng.permutation(x[mask])
                z = coef[0] * (s["endpoint"] + d) + x @ coef[1:]
                a, b = ranking(i, j, y, z)
                loss += a
                n += b
                # Center each exponential tilt so that its pre-assignment
                # total outgoing mass is unchanged. Compare identities.
                base = s["endpoint"] + d
                shift = np.log(
                    np.bincount(i, np.exp(base))[i] / np.bincount(i, np.exp(z))[i]
                )
                q = uc.sample(
                    r,
                    best["factor"] * (z + shift + best["shift"]),
                    np.zeros_like(f),
                    0.0,
                    1110000 + 1000 * code + idx,
                )
                stats.append(uc.measure(q, y))
            out[name + ("_shuffled" if scramble else "")] = dict(
                nll=loss / n,
                eligible=n,
                **{k: np.mean([r[k] for r in stats]) for k in stats[0]}
            )
    return out
