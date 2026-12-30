"""Native ULTRA-SR evaluation of the magnitude version of the conditional bridge."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from scipy.special import expit
from . import ultra_sr as u
from .continuous_bridge import moments, SIGMA, END_SD, ridge, green

T = 4
S = np.arange(1, T)
G = SIGMA**2 * green(S[:, None], S, T)
VAR = np.diag(moments(np.zeros((T - 1, 2)), S, SIGMA, END_SD)[1])


def field(frame, grid, r, scale):
    # Use the same local depth standardization as the frozen detector.
    sd = r / grid[1][::-1]
    y = gaussian_filter(frame.astype(float), np.maximum(0.65, scale * sd))
    mu = gaussian_filter(y.mean(1), 10)
    st = np.sqrt(np.maximum(gaussian_filter((y * y).mean(1), 10) - mu**2, 1))
    return ((y - mu[:, None]) / st[:, None]).clip(-4, 8)


def read(im, p, grid, r):
    xy = (p * r - grid[0]) / grid[1]
    return map_coordinates(im, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")


def linear(a, b, i, j, r):
    x = a[i, :2] / r
    return x[:, None, :] + (b[j, :2] / r - x)[:, None, :] * (S[:, None] / T)


def design(images, line, grid, r):
    f = np.empty((*line.shape, 2))
    for t, im in enumerate(images):
        for k, v in enumerate(np.eye(2)):
            for l, h in enumerate((0.5, 1.25)):
                f[:, t, k, l] = read(im, line[:, t] + v * h, grid, r) - read(
                    im, line[:, t] - v * h, grid, r
                )
    return np.einsum("st,btkl->bskl", G, f)


def reference(a, b, ids, end_ids, truth, r):
    i, j = u.links(ids, end_ids)
    line = linear(a, b, i, j, r)
    target = np.full_like(line, np.nan)
    for t, gt in enumerate(truth):
        _, ix, iy = np.intersect1d(ids[i], gt[:, 0], return_indices=True)
        target[ix, t] = gt[iy, 1:] / r
    return line, target


def edges(a, b, images, grid, r, coef):
    k = min(len(b), 12)
    i = np.repeat(np.arange(len(a)), k)
    j = cKDTree(b[:, :2]).query(a[:, :2], k=k)[1].reshape(-1) if k else i.copy()
    line = linear(a, b, i, j, r)
    shift = design(images, line, grid, r) @ coef
    x = np.column_stack(
        [
            np.ones(len(i)),
            np.log1p(np.linalg.norm(a[i, :2] - b[j, :2], axis=1) / r),
            5 * abs(a[i, 3] - b[j, 3]),
            np.minimum(a[i, 2], b[j, 2]) / 2,
        ]
    )
    # Gaussian convolution integrates amplitude over each time marginal.
    blurred = [
        gaussian_filter(im, np.sqrt(v) * r / grid[1][::-1])
        for im, v in zip(images, VAR)
    ]
    data = {"endpoints": x}
    for name, path in [("brownian", line), ("guided", line + shift)]:
        z = np.stack([read(im, path[:, t], grid, r) for t, im in enumerate(blurred)], 1)
        data[name] = np.column_stack([x, z.mean(1), z.min(1)])
    return i, j, data


def classify(X, y):
    def fun(w):
        z = X @ w
        return (np.logaddexp(0, z) - y * z).sum() + 0.5 * w @ w, X.T @ (
            expit(z) - y
        ) + w

    fit = minimize(fun, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def train(dev, cfg, images, grid):
    r = cfg["r"]
    peaks, ids, _ = u.observations(*dev, r, False)
    examples = []
    X, Y = [], []
    for t in range(len(images) - 2 * T):
        a, b = peaks[t], peaks[t + 2 * T]
        iv, jv = ids[t], ids[t + 2 * T]
        im = images[t + 2 : t + 2 * T : 2]
        line, true = reference(a, b, iv, jv, dev[1][t + 2 : t + 2 * T : 2], r)
        mask = np.isfinite(true).all(-1)
        X.append(design(im, line, grid, r)[mask])
        Y.append((true - line)[mask])
        examples.append((a, b, iv, jv, im))
    coef = ridge(np.concatenate(X), np.concatenate(Y))
    rows = []
    for a, b, iv, jv, im in examples:
        i, j, data = edges(a, b, im, grid, r, coef)
        rows.append((a, b, iv, jv, i, j, data))
    y = np.concatenate(
        [(iv[i] == jv[j]) & (iv[i] >= 0) for _, _, iv, jv, i, j, _ in rows]
    )
    laws = {}
    calibration = {}
    for key in rows[0][-1]:
        w = classify(np.concatenate([row[-1][key] for row in rows]), y)

        def score(h):
            return u.metrics(
                sum(
                    u.counts(
                        a, b, iv, jv, u.assign(len(a), len(b), i, j, data[key] @ w - h)
                    )
                    for a, b, iv, jv, i, j, data in rows
                )
            )["f1"]

        h = max(np.arange(-5, 2.01, 0.25), key=score)
        laws[key] = (w, h)
        if key in ("guided", "brownian"):
            total = sum(
                len(u.links(dev[1][t][:, 0], dev[1][t + 2 * T][:, 0])[0])
                for t in range(len(rows))
            )

            def full(h):
                tp = n = 0
                for a, b, iv, jv, i, j, data in rows:
                    q = u.assign(len(a), len(b), i, j, data[key] @ w - h)
                    tp += u.counts(a, b, iv, jv, q)[0]
                    n += (q >= 0).sum()
                return 2 * tp / (total + n)

            cut = max(np.arange(-5, 2.01, 0.25), key=full)
            z = np.concatenate([row[-1][key] @ w for row in rows])
            calibration[key] = (cut, z, y)
    return coef, laws, calibration


def label_shift(source_z, y, target_z):
    """Estimate prevalence on the unlabelled prefix under stable score histograms."""
    bins = np.r_[-np.inf, np.arange(-12, 5), np.inf]

    def hist(z):
        a = np.histogram(z, bins)[0] + 0.5
        return a / a.sum()

    pos, neg = hist(source_z[y]), hist(source_z[~y])
    n = np.histogram(target_z, bins)[0]
    fit = minimize_scalar(
        lambda p: -n @ np.log(p * pos + (1 - p) * neg),
        bounds=(1e-5, 1 - 1e-5),
        method="bounded",
    )
    prior = y.mean()
    delta = np.log(fit.x / (1 - fit.x)) - np.log(prior / (1 - prior))
    return float(prior), float(fit.x), float(delta)


def compose(qs):
    p = qs[0].copy()
    for q in qs[1:]:
        ok = p >= 0
        p[ok] = q[p[ok]]
    return p


def evaluate(root, k, prepared=None):
    cfg, dev, test = u.prepare(root, k) if prepared is None else prepared
    r = cfg["r"]
    raw, _, g, _ = u.load(root / "test_data" / ("net_002" if k == 1 else "net_001"))
    coef, laws, cal = train(dev, cfg, [field(x, g, r, cfg["scale"]) for x in raw], g)
    gate = u.train(dev, r, False)[0]
    raw, _, grid, _ = u.load(root / "challenge_data" / f"simu{k}")
    peaks, gt = test
    hist = list(u.history(peaks, r, gate))
    paths = {key: [] for key in [*laws, "history", "no_shift"]}
    bank = {key: [] for key in cal}
    starts = range(0, len(peaks) - T, T)
    for t in starts:
        a, b = peaks[t], peaks[t + T]
        im = [field(x, grid, r, cfg["scale"]) for x in raw[t + 1 : t + T]]
        i, j, features = edges(a, b, im, grid, r, coef)
        for key, (w, h) in laws.items():
            if key in bank:
                bank[key].append((i, j, features[key] @ w))
            paths[key].append(u.assign(len(a), len(b), i, j, features[key] @ w - h))
        w, h = laws["guided"]
        paths["no_shift"].append(
            u.assign(len(a), len(b), i, j, features["brownian"] @ w - h)
        )
        paths["history"].append(compose(hist[t : t + T]))
    # Reserve gap 24 as a guard, so the adaptation and scoring endpoints are disjoint.
    adapted = {}
    for key, (cut, source_z, y) in cal.items():
        prior, p, shift = label_shift(
            source_z, y, np.concatenate([row[2] for row in bank[key][:24]])
        )
        entry = dict(source_prior=prior, estimated_prior=p, shift=shift, cut=cut)
        for name, h in [("fixed", cut), ("adaptive", cut - shift)]:
            entry[name] = [
                u.assign(len(peaks[t]), len(peaks[t + T]), i, j, z - h)
                for t, (i, j, z) in zip(starts[25:], bank[key][25:])
            ]
        adapted[key] = entry
    # Challenge identities first enter after every association is frozen.
    _, ids, loc = u.observations(peaks, gt, r, False)
    for key, entry in adapted.items():
        for name in ("fixed", "adaptive"):
            tp = pred = total = 0
            for t, q in zip(starts[25:], entry[name]):
                tp += int(u.counts(peaks[t], peaks[t + T], ids[t], ids[t + T], q)[0])
                pred += int((q >= 0).sum())
                total += len(u.links(gt[t][:, 0], gt[t + T][:, 0])[0])
            entry[name] = dict(
                tp=tp, pred=pred, total=total, all_f1=2 * tp / (pred + total)
            )
    links = {}
    blocks = {}
    for key, qs in paths.items():
        rows = []
        for t, q in zip(starts, qs):
            c = u.counts(peaks[t], peaks[t + T], ids[t], ids[t + T], q)
            total = len(u.links(gt[t][:, 0], gt[t + T][:, 0])[0])
            rows.append(np.r_[c, (q >= 0).sum(), total])
        blocks[key] = np.array(rows).reshape(31, 4, -1).sum(1)
        c = blocks[key].sum(0)
        links[key] = dict(
            **u.metrics(c),
            eight=u.trajectory_counts(qs, ids[::T], lag=2),
            all_pred=int(c[6]),
            all_truth=int(c[7]),
            all_f1=2 * c[0] / (c[6] + c[7]),
        )
    # Adjacent intervals may share an endpoint. Use contiguous blocks of four gaps.
    wt = np.random.default_rng(9404).multinomial(31, np.full(31, 1 / 31), size=5000)
    delta = {}
    for control in ("brownian", "no_shift"):
        for name, pred in [("f1", 1), ("all_f1", 6)]:

            def estimate(method):
                vals = wt @ blocks[method]
                return 2 * vals[:, 0] / (vals[:, pred] + vals[:, pred + 1])

            delta[control + "_" + name] = np.quantile(
                estimate("guided") - estimate(control), [0.025, 0.975]
            ).tolist()
    errors = {key: [] for key in ["brownian", "guided", "offset"]}
    for t in starts:
        line, true = reference(
            peaks[t], peaks[t + T], ids[t], ids[t + T], gt[t + 1 : t + T], r
        )
        for key in errors:
            pred = line
            if key != "brownian":
                offset = 37 if key == "offset" else 0
                im = [
                    field(raw[(t + s + offset) % len(raw)], grid, r, cfg["scale"])
                    for s in S
                ]
                pred = line + design(im, line, grid, r) @ coef
            errors[key].append(((true - pred) ** 2).sum(-1))
    position = {}
    for key, values in errors.items():
        e = np.concatenate(values)
        mask = np.isfinite(e)
        position[key] = dict(
            n=int(mask.sum()),
            rmse_um=1000 * r * np.sqrt(np.nanmean(e)),
            coverage90=np.mean((e / VAR <= -2 * np.log(0.1))[mask]),
        )
    return dict(
        radius_mm=r,
        detector_sd=cfg["scale"],
        threshold=cfg["threshold"],
        gate=gate,
        force=coef.tolist(),
        fits={key: [w.tolist(), h] for key, (w, h) in laws.items()},
        localization=loc,
        links=links,
        conditional_position=position,
        delta95=delta,
        adapted=adapted,
        intervals=len(starts),
    )
