"""Joint detection and four-step linking on native ULTRA-SR magnitude movies."""

from dataclasses import dataclass
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from . import ultra_bridge as ub
from .ultra_bridge import u
from .continuous_bridge import OUT


@dataclass
class Gap:
    a: np.ndarray
    b: np.ndarray
    i: np.ndarray
    j: np.ndarray
    x: np.ndarray
    line: np.ndarray
    field: np.ndarray
    grid: np.ndarray
    r: float
    prior: np.ndarray
    patch: np.ndarray


def peaks(frame, grid, cfg):
    p = next(u.detect([frame], grid, cfg["r"], cfg["scale"]))
    return np.column_stack([p, (p[:, 2] < cfg["threshold"]).astype(int)])


def generate(p, near, far, im, raw, grid, r):
    """Infer additional endpoint proposals from reciprocal interior peaks."""
    if not (len(near) and len(far)):
        return p
    d, j = cKDTree(far[:, :2]).query(near[:, :2])
    ii = cKDTree(near[:, :2]).query(far[:, :2])[1]
    keep = (d < 4 * r) & (ii[j] == np.arange(len(j)))
    x = near[keep, :2] + 0.5 * (near[keep, :2] - far[j[keep], :2])
    uv = (x - grid[0]) / grid[1]
    ok = (cKDTree(p[:, :2]).query(x)[0] > 0.8 * r) & (uv > 1).all(1) & (uv < 510).all(1)
    x = x[ok]
    h = ub.read(im, x / r, grid, r)
    amp = ub.read(raw.astype(float) / 255, x / r, grid, r)
    return np.vstack([p, np.column_stack([x, h, amp, np.full(len(h), 2)])])


def pairs(a, b, r):
    # Preserve the original neighbour set when new endpoints are proposed.
    parts = []
    for rows, cols in (
        (a[:, 4] == 0, b[:, 4] == 0),
        (a[:, 4] == 0, b[:, 4] > 0),
        (a[:, 4] > 0, np.ones(len(b), bool)),
    ):
        ia, jb = np.flatnonzero(rows), np.flatnonzero(cols)
        k = min(len(jb), 12 if not parts else 5)
        if k:
            idx = cKDTree(b[jb, :2]).query(a[ia, :2], k=k)[1].reshape(-1)
            parts.append(np.stack([np.repeat(ia, k), jb[idx]]))
    return np.concatenate(parts, axis=1) if parts else np.empty((2, 0), int)


def build(raw, grid, cfg, coef):
    """Only frames 0, 1, 3 and 4 are visible. Frame 2 is never passed here."""
    if raw.shape != (4, 512, 512):
        raise ValueError("Expected four visible 512 by 512 ULTRA-SR frames")
    r = cfg["r"]
    field = [ub.field(z, grid, r, cfg["scale"]).astype("f") for z in raw]
    p, q, s, t = [peaks(z, grid, cfg) for z in raw]
    q, s = q[q[:, 4] == 0], s[s[:, 4] == 0]
    a = generate(p, q, s, field[0], raw[0], grid, r)
    b = generate(t, s, q, field[3], raw[3], grid, r)
    i, j = pairs(a, b, r)
    line = ub.linear(a, b, i, j, r)
    f = [field[1], np.zeros_like(field[1]), field[2]]
    shift = ub.design(f, line, grid, r) @ coef
    pos = line + shift
    dist = np.linalg.norm(a[i, :2] - b[j, :2], axis=1) / r
    amp = a[i, 3] + b[j, 3]
    z = np.minimum(a[i, 2], b[j, 2])
    x = [
        np.ones(len(i)),
        np.log1p(dist),
        dist.clip(0, 10),
        5 * abs(a[i, 3] - b[j, 3]),
        amp,
        z,
        np.maximum(a[i, 2], b[j, 2]),
    ]
    patch = []
    for l in (0, 2):
        im = f[l]
        blur = gaussian_filter(im, np.sqrt(ub.VAR[l]) * r / grid[1][::-1])
        x.extend(
            [
                ub.read(im, pos[:, l], grid, r),
                ub.read(blur, pos[:, l], grid, r),
                ub.read(im, line[:, l], grid, r),
            ]
        )
        patch.extend(
            [
                ub.read(im, line[:, l] + np.array([dx, dy]), grid, r)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            ]
        )
    for h in (7, 8, 9):
        x.extend([np.minimum(x[h], x[h + 3]), abs(x[h] - x[h + 3])])
    for c in (1, 2):
        x.append((a[i, 4] == c).astype(float) + (b[j, 4] == c))
    for l, g in [(0, q), (2, s)]:
        d = cKDTree(g[:, :2]).query(line[:, l] * r)[0] / r
        x.append(np.minimum(d, 4))
    return Gap(
        a,
        b,
        i,
        j,
        np.stack(x, 1).astype("f"),
        line.astype("f"),
        np.stack([f[0], f[2]]),
        grid,
        r,
        shift.astype("f"),
        np.stack(patch, 1).astype("f"),
    )


def original(g):
    return (g.a[g.i, 4] == 0) & (g.b[g.j, 4] == 0)


def active(g, score, cut, only=False):
    score = score.ravel()
    mask = original(g) if only else np.ones(len(score), bool)
    q = u.assign(len(g.a), len(g.b), g.i[mask], g.j[mask], score[mask] - cut)
    return np.flatnonzero((q[g.i] == g.j) & mask)


def labels(g, gt):
    # Reference geometry only for demo training, or after prediction for reporting.
    def match(p, truth):
        ids = np.full(len(p), -1)
        for kind in range(3):
            loc = np.flatnonzero(p[:, 4] == kind)
            remaining = truth[~np.isin(truth[:, 0], ids[ids >= 0])]
            if len(loc):
                ids[loc] = u.match(p[loc], remaining, g.r)[0]
        return ids

    a, b = match(g.a, gt[0]), match(g.b, gt[-1])
    return (a[g.i] >= 0) & (a[g.i] == b[g.j])


def counts(g, idx, gt):
    # Match only the emitted endpoints, penalizing every false prediction and miss.
    a, b = g.a[g.i[idx]], g.b[g.j[idx]]
    left = u.match(a, gt[0], g.r)[0]
    right = u.match(b, gt[-1], g.r)[0]
    ok = (left >= 0) & (left == right)
    added = (a[:, 4] > 0) | (b[:, 4] > 0)
    projected = (a[:, 4] == 2) | (b[:, 4] == 2)
    return np.array(
        [
            ok.sum(),
            len(idx),
            len(u.links(gt[0][:, 0], gt[-1][:, 0])[0]),
            added.sum(),
            (added & ok).sum(),
            projected.sum(),
            (projected & ok).sum(),
        ],
        int,
    )


def metrics(c):
    tp, n, total, extra, good, proj, valid = map(int, c)
    return dict(
        tp=tp,
        links=n,
        truth=total,
        precision=tp / max(n, 1),
        recall=tp / max(total, 1),
        f1=2 * tp / max(n + total, 1),
        extra=extra,
        extra_correct=good,
        extrapolated=proj,
        extrapolated_correct=valid,
    )


def fit(rows, truth, only):
    y = [labels(g, t) for g, t in zip(rows, truth)]
    mask = [original(g) if only else np.ones(len(g.i), bool) for g in rows]
    x = np.concatenate([g.x[m] for g, m in zip(rows, mask)]).astype(float)
    return ub.classify(x, np.concatenate([l[m] for l, m in zip(y, mask)]))


CUTS = np.arange(-5, 2.01, 0.25)


def tune(rows, truth, logits, only=False):
    def f(h):
        return metrics(
            sum(
                counts(g, active(g, z, h, only), t)
                for g, t, z in zip(rows, truth, logits)
            )
        )["f1"]

    return float(max(CUTS, key=f))


def sequences(root, k):
    cfg = json.loads((OUT / "continuous_bridge.json").read_text())["ultra"][str(k)]
    coef = np.array(cfg["force"])
    det = dict(scale=cfg["detector_sd"], threshold=cfg["threshold"], r=cfg["radius_mm"])
    for dev in [True, False]:
        folder = (
            root / "test_data" / ("net_002" if k == 1 else "net_001")
            if dev
            else root / "challenge_data" / f"simu{k}"
        )
        raw, truth, grid, r = u.load(folder)
        assert np.isclose(r, det["r"])
        stride = 2 if dev else 1
        starts = range(0, len(raw) - 4 * stride, 1 if dev else 4)
        yield raw, truth, grid, det, coef, stride, starts


def make(seq, t):
    raw, truth, grid, cfg, coef, s, _ = seq
    return build(raw[t + s * np.array([0, 1, 3, 4])], grid, cfg, coef)


def references(seq):
    return [seq[1][t : t + 4 * seq[5] + 1 : seq[5]] for t in seq[6]]
