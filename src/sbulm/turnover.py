"""Exploratory refit after changing the lifetime distribution."""

import numpy as np
from . import utility_cover as law


def acoustics(row, permute=False):
    # Retain all earlier IQ features. Only the new log ratio is shuffled.
    x = row[-1]
    if permute:
        x = np.random.default_rng(108 + len(x)).permutation(x)
    return (*row[:6], np.column_stack([row[6], x]), x)


def train(rows):
    base = law.train(rows, False)
    iq = law.train(rows, True)
    full = law.train([acoustics(r) for r in rows], True)
    return base, iq, full


def test(rows, models, code):
    m, iq, full = models
    output = {}
    for idx, r in enumerate(rows):
        motion, signal = law.scores(r, (m, iq))
        extra = law.scores(acoustics(r), (m, full))[1]
        shuffled = law.scores(acoustics(r, True), (m, full))[1]
        tmp = {}
        for name, s in [
            ("motion", motion),
            ("iq", signal),
            ("learned", extra),
            ("shuffle", shuffled),
            ("count", extra),
        ]:
            q = law.sample(
                r,
                s,
                m[1],
                2.0 if name == "count" else 0.0,
                1080000 + 1000 * code + 64 * int(r[3]) + idx % 64,
            )
            tmp[name] = law.measure(q, r[2])
        output.setdefault(str(r[3]), []).append(tmp)
    return {
        k: {
            name: {key: np.mean([r[name][key] for r in v]) for key in fields}
            for name, fields in v[0].items()
        }
        for k, v in output.items()
    }


def lifetime_features(r):
    i, j, _, _, f = r[:5]
    n = int(f[1])
    # Fragment time histogram, maximum concurrent fragments, and fractions
    # without any eligible predecessor or successor. No simulator flag at test.
    mass = f[5:11] / n
    return np.r_[
        1,
        f[2:5] / n,
        mass,
        f[-1] / np.sqrt(n),
        mass[0] + mass[-1],
        np.log(n),
        len(i) / n**2,
    ]


def lifetime_fit(standard, short):
    from scipy.optimize import minimize
    from scipy.special import expit

    data = standard + short
    X = np.stack([lifetime_features(r) for r in data])
    mu, sd = X.mean(0), X.std(0).clip(min=0.01)
    mu[0], sd[0] = 0.0, 1.0
    X = (X - mu) / sd
    y = np.arange(len(X)) >= len(standard)

    def objective(w):
        s = X @ w
        return (
            np.sum(np.logaddexp(0, s) - y * s) + 0.5 * w @ w,
            X.T @ (expit(s) - y) + w,
        )

    ans = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    if not ans.success:
        raise RuntimeError(ans.message)
    return mu, sd, ans.x


def adaptive(rows, original, mixed, fit, code):
    from scipy.special import expit

    mu, sd, w = fit
    result = {}
    for idx, r in enumerate(rows):
        prob = expit(((lifetime_features(r) - mu) / sd) @ w)
        seed = 1080000 + 1000 * code + 64 * int(r[3]) + idx % 64
        short = np.random.default_rng(seed + 47000).random(32) < prob
        a = law.scores(r, original)[0]
        b = law.scores(r, mixed[:2])[1]
        c = law.scores(acoustics(r), (mixed[0], mixed[2]))[1]
        q = law.sample(r, a, original[0][1], 0.0, seed)
        scores = {}
        for name, s in [("adaptive", b), ("adaptive_echo", c)]:
            z = law.sample(r, s, mixed[0][1], 0.0, seed)
            scores[name] = dict(
                law.measure(np.where(short[:, None], z, q), r[2]), short=prob
            )
        result.setdefault(str(r[3]), []).append(scores)
    return {
        k: {
            name: {key: np.mean([r[name][key] for r in v]) for key in fields}
            for name, fields in v[0].items()
        }
        for k, v in result.items()
    }
