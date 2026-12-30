"""Learn circular phase forecasts on measured ULMShare before any injection."""

import numpy as np
from scipy.special import i0e, i1e
from scipy.optimize import minimize
from .local_memory import iq, unit, trend


def movie(root, code):
    data = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    psf = iq.jb.hb.donors(data[:48])["psf"]
    return data[48:], psf


def chains(prepared):
    data, psf = prepared
    tracks = iq.jb.hb.donors(data)["chains"]
    t, z, x = np.vstack(tracks).T
    dz, dx = np.mgrid[-4:5, -4:5]
    crop = data[t[:, None, None], z[:, None, None] + dz, x[:, None, None] + dx]
    coef = (crop * psf.conj()).sum((1, 2)) / ((abs(psf) ** 2).sum() + 0.25)
    return np.split(coef, np.cumsum(list(map(len, tracks)))[:-1])


def features(c, h, kind):
    if c.shape[-1] != 3:
        raise ValueError("Three complex samples required")
    a = unit(c[..., 1:] * c[..., :-1].conj())
    u = a.mean(-1)
    m = abs(c)
    one = np.ones_like(u.real)
    if kind in ("hold", "drift"):
        return one[..., None]
    # Real and imaginary parts of the first circular moment of increments.
    stable = [one, u.real, abs(u), u.imag]
    if kind == "step":
        stable = [one, u.real, u.imag]
    if kind == "full":
        stable.extend(
            [
                a[..., 1].real,
                a[..., 1].imag,
                np.log1p(m.mean(-1)),
                m.std(-1) / (1 + m.mean(-1)),
                np.log1p(m[..., 2]) - np.log1p(m[..., 0]),
            ]
        )
    return np.stack(stable, axis=-1)


def design(c, h, kind):
    f = features(c, h, kind)
    a = np.broadcast_to(np.asarray(h, dtype=float) / 7, c.shape[:-1])
    return np.concatenate([f, f * a[..., None], f * a[..., None] ** 2], axis=-1)


def direction(c, h, kind):
    if kind == "drift":
        return unit(unit(c[..., 1:] * c[..., :-1].conj()).mean(-1)) ** h
    return np.ones(c.shape[:-1], complex)


def fit(tracks, kind):
    # All available windows on training mice, with labels from the same chain.
    c, z, h = [], [], []
    for a in tracks:
        for j in range(3, len(a)):
            for lag in range(1, min(len(a) - j, 7) + 1):
                c.append(a[j - 3 : j])
                z.append(unit(a[j + lag - 1] * a[j - 1].conj()))
                h.append(lag)
    c, h = np.array(c), np.asarray(h)
    X = design(c, h, kind)
    y = np.asarray(z) * direction(c, h, kind).conj()
    y = np.column_stack([y.real, y.imag])
    mask = np.ones_like(y[0])
    if kind in ("hold", "drift"):
        mask[1] = 0

    def loss(w):
        a = X @ w.reshape(-1, 2) * mask
        k = np.maximum(1e-10, np.linalg.norm(a, axis=1))
        value = (np.log(i0e(k)) + k - (a * y).sum(1)).mean()
        grad = X.T @ ((i1e(k) / i0e(k) / k)[:, None] * a - y) * mask / len(X)
        return value + 0.0001 * w @ w, grad.ravel() + 0.0002 * w

    res = minimize(
        loss,
        np.zeros(2 * X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=600, ftol=1.0e-11),
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(-1, 2) * mask


def forecast(c, h, model, kind):
    v = design(c, h, kind) @ model
    z = (v[..., 0] + 1j * v[..., 1]) * direction(c, h, kind)
    k = abs(z)
    return unit(c[..., 2]) * unit(z), k


def ranking(score, target):
    ix = np.argsort(score)
    q = max(1, len(ix) // 4)
    return target[ix[-q:]].mean() - target[ix[:q]].mean()


def evaluate(tracks, models):
    c = np.stack([a[:5] for a in tracks])
    prefix = c[:, :3]
    y = unit(c[:, 3:])
    u = trend(prefix)
    drift = unit(prefix[:, 2, None]) * unit(u[:, None]) ** np.array([1, 2])
    fixed = (drift.conj() * y).real.mean(1)
    hold = (unit(prefix[:, 2, None]).conj() * y).real.mean(1)
    out = {}
    for name, w in models.items():
        mu, k = forecast(
            np.broadcast_to(prefix[:, None], (len(c), 2, 3)), np.array([1, 2]), w, name
        )
        cs = (mu.conj() * y).real
        angle = abs(np.angle(mu * unit(prefix[:, 2, None]).conj()))
        out[name] = dict(
            cosine=cs.mean(),
            advance=angle.mean(),
            nll=(np.log(2 * np.pi * i0e(k)) + k * (1 - cs)).mean(),
            rank=ranking(k.mean(1), fixed),
        )
    return dict(
        count=len(c),
        hold=hold.mean(),
        drift=fixed.mean(),
        scores=out,
        step_rank=ranking(u.real, fixed),
        step_hold_rank=ranking(u.real, hold),
        modulus_rank=ranking(abs(u), fixed),
        amplitude_rank=ranking(abs(prefix).mean(1), fixed),
        advance=abs(np.angle(unit(u))).mean() * 1.5,
    )


def train_native(prepared):
    tracks = {k: chains(v) for k, v in prepared.items()}
    train = tracks[10] + tracks[11]
    models = {
        kind: fit(train, kind) for kind in ("hold", "drift", "step", "stable", "full")
    }
    return models, dict(
        train=len(train),
        weights={k: v.tolist() for k, v in models.items()},
        rows={str(k): evaluate(tracks[k], models) for k in [12, *iq.TEST]},
    )
