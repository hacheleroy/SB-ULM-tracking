"""Self-supervision with complex ULMShare data. No injections or identity labels."""

from scipy.ndimage import maximum_filter
import numpy as np
import torch
from torch import nn
from . import residual_bridge as rb
from .residual_bridge import jb, tf, TEST, IDS, OUT


def background(model, obs):
    level = jb.level(obs, model[1].mean())
    pred = np.zeros_like(obs[:, 0])
    for a in np.unique(level):
        ix = level == a
        _, W = jb.operators(jb.augmented(model, a), True)
        pred[ix] = np.fft.ifft2(np.einsum("xyj,bjxy->bxy", W, np.fft.fft2(obs[ix])))
    return pred


def features(obs, model, motion=True):
    # Four prefix and five future measurements, never the central frame.
    if obs.shape[1:] != (9, 25, 25):
        raise ValueError("Expected nine observed frames")
    z = obs[:, :, 5:20, 5:20].transpose(0, 2, 3, 1).reshape(-1, 9)
    base = background(model, obs)[:, 5:20, 5:20].reshape(-1)
    signal = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if not motion and (dx or dy):
                continue
            tracks = []
            for t, h in [(2, -2), (3, -1), (4, 1), (5, 2)]:
                tracks.append(
                    obs[
                        :, t, 5 + dx * h : 20 + dx * h, 5 + dy * h : 20 + dy * h
                    ].reshape(-1)
                )
            a, b, c, d = tracks
            step = b * a.conj() + d * c.conj()
            step = step / (abs(step) + 0.3)
            signal.append(
                np.stack([(b + c) * 0.5, (b * step + c * step.conj()) * 0.5], 1)
            )
    candidates = np.stack(signal, 1)
    scale = np.sqrt(0.1 + (abs(z) ** 2).mean(-1))
    local = candidates / scale[:, None, None]
    coherence = (local[:, :, 0] * local[:, :, 1].conj()).real
    weights = np.exp(np.clip(coherence, -4, 4))
    motion_mean = (weights[:, :, None] * candidates).sum(1) / weights.sum(
        1, keepdims=True
    )
    # Complex basis and phase-invariant context. Shared phase rotations of
    # observations and target commute with both the linear and gated heads.
    basis = np.column_stack([z, base, motion_mean])
    align = basis * base.conj()[:, None] / (scale**2)[:, None]
    context = np.column_stack(
        [np.log(scale), abs(basis) / scale[:, None], align.real, align.imag]
    )
    return torch.tensor(basis, dtype=torch.complex64), torch.tensor(
        context, dtype=torch.float32
    )


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(37, 24), nn.SiLU(), nn.Linear(24, 25))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, B, X):
        h = self.net(X)
        alpha = torch.complex(h[:, :12], h[:, 12:24])
        mean = B[:, 9] + 0.1 * (B * alpha).sum(1)
        var = (h[:, 24].clamp(-6, 10)).exp()
        return mean, var


def fit(train, y, seed):
    torch.manual_seed(seed)
    net = Predictor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.04)
    for _ in range(12):
        for ix in torch.randperm(len(y)).split(1024):
            pred, v = net(train[0][ix], train[1][ix])
            loss = (v.log() + (pred - y[ix]).abs().square() / v).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def ridge(B, y):
    b = B.numpy().astype(complex)
    return np.linalg.solve(
        b.conj().T @ b + len(y) * 0.01 * np.eye(b.shape[1]),
        b.conj().T @ (y.numpy() - b[:, 9]),
    )


def linear(B, w):
    b = B.numpy()
    return b[:, 9] + b @ w


def split(movie, start):
    z = tf.tiles(movie[start : start + 20]).reshape(-1, 10, 25, 25)
    return np.delete(z, 4, axis=1), torch.as_tensor(
        z[:, 4, 5:20, 5:20].reshape(-1), dtype=torch.complex64
    )


def peak_support(obs):
    # Candidate neighbourhoods are specified without seeing the target.
    amp = abs(obs[:, [3, 4]])
    peaks = (maximum_filter(amp, size=(1, 1, 5, 5)) == amp) & (amp > 4)
    near = maximum_filter(peaks, size=(1, 1, 5, 5)).all(1)
    return near[:, 5:20, 5:20].reshape(-1)


def scores(pred, var, y, bright, near):
    err = abs(pred - y) ** 2
    total = abs(y) ** 2
    return dict(
        nmse=err.sum() / total.sum(),
        peaks=err[near].sum() / max(total[near].sum(), 1e-12),
        bright=err[bright].sum() / total[bright].sum(),
        nll=(np.log(np.pi * var) + err / var).mean(),
        coverage90=(err <= -np.log(0.1) * var).mean(),
    )


def run(root, code):
    movie = tf.split_movie(np.load(root / f"iq{IDS.get(code,code)}.npy"))
    model = jb.covariance(movie[:48])
    obs, y = split(movie, 48)
    held, z = split(movie, 68)
    train = features(obs, model)
    test = features(held, model)
    select = train[0].abs().square().mean(1)
    energy = test[0].abs().square().mean(1)
    bright = (energy >= torch.quantile(select, 0.90)).numpy()
    near = peak_support(held)
    if not near.any():
        raise ValueError("No paired peak neighbourhoods")
    methods = {}
    for key, f in [
        ("linear_time", lambda b: (b[:, 3] + b[:, 4]) / 2),
        ("background", lambda b: b[:, 9]),
        ("ridge", lambda b: linear(b, ridge(train[0], y))),
    ]:
        a = f(train[0])
        b = f(test[0])
        a = np.asarray(a)
        b = np.asarray(b)
        variance = np.mean(abs(a - y.numpy()) ** 2)
        methods[key] = (b, variance)
    for motion, key in [(False, "static"), (True, "gated")]:
        tr, te = (
            (train, test)
            if motion
            else (features(obs, model, False), features(held, model, False))
        )
        net = fit(tr, y, 9631)
        with torch.no_grad():
            mu, var = net(*te)
            methods[key] = (mu.numpy(), var.numpy())
        if motion:
            # Randomize relative temporal phases in the held context only.
            rng = np.random.default_rng(9632)
            control = held * np.exp(
                1j * rng.uniform(-np.pi, np.pi, (*held.shape[:2], 1, 1))
            )
            with torch.no_grad():
                mu, v = net(*features(control, model))
                methods["scrambled"] = (mu.numpy(), v.numpy())
    reconstructed = bridge(root, movie, model, np.concatenate([obs, held]))
    a, b = np.split(reconstructed, 2)
    methods["bridge"] = (b, np.mean(abs(a - y.numpy()) ** 2))
    for key, first, second in [("innovations", None, None), ("with_bridge", a, b)]:
        w = conservative(train[0], y, first)
        mu = test[0][:, 9].numpy() + conservative(test[0], None, second) @ w
        mu0 = train[0][:, 9].numpy() + conservative(train[0], None, first) @ w
        methods[key] = (mu, np.mean(abs(mu0 - y.numpy()) ** 2))
    return dict(
        peak_pixels=int(near.sum()),
        bridge_coefficient=[w[-1].real, w[-1].imag],
        bright_fraction=bright.mean(),
        points=len(z),
        scores={
            key: scores(a, v, z.numpy(), bright, near)
            for key, (a, v) in methods.items()
        },
    )


def summarize(rows):
    # Use double precision for aggregation both before and after JSON round trips.
    for movie in rows.values():
        for metrics in movie["scores"].values():
            for key, value in metrics.items():
                metrics[key] = float(value)
    mean = {
        key: {
            m: float(np.mean([d["scores"][key][m] for d in rows.values()])) for m in v
        }
        for key, v in rows["13"]["scores"].items()
    }
    intervals = {}
    ix = np.random.default_rng(9607).integers(0, 8, (10000, 8))
    for key in ["background", "ridge", "static"]:
        for metric in ["nmse", "bright", "nll"]:
            v = {
                a: b["scores"]["gated"][metric] - b["scores"][key][metric]
                for a, b in rows.items()
            }
            v["15"] = (v["15"] + v.pop("25")) / 2
            d = np.array(list(v.values()))
            intervals[key + "_" + metric] = [
                d.mean(),
                *np.quantile(d[ix].mean(1), [0.025, 0.975]),
            ]
    for k, ref in [
        ("innovations", "background"),
        ("with_bridge", "innovations"),
        ("with_bridge", "background"),
        ("bridge", "background"),
    ]:
        for m in ["nmse", "bright", "peaks"]:
            v = {i: d["scores"][k][m] - d["scores"][ref][m] for i, d in rows.items()}
            v["15"] = (v["15"] + v.pop("25")) / 2
            d = np.array(list(v.values()))
            intervals[k + "_" + ref + "_" + m] = [
                d.mean(),
                *np.quantile(d[ix].mean(1), [0.025, 0.975]),
            ]
    return dict(rows=rows, mean=mean, deltas=intervals)


def bridge(root, movie, model, observed):
    # Only observed values enter the previous residual bridge. The source
    # calibration is frozen and PSF estimation uses the current prefix alone.
    import json

    cfg = jb.mb.fit(jb.pr.measured(root, 10))
    template = jb.hb.donors(movie[:48])["psf"]
    psf = np.zeros_like(cfg["psf"])
    psf[:9, :9] = template
    cfg["psf"] = np.roll(psf, (-4, -4), axis=(0, 1))
    net = rb.restore(json.loads((OUT / "residual_weights.json").read_text())["joint"])
    placeholder = np.insert(observed, 4, np.nan, axis=1)
    obs = jb.pr.native_obs(placeholder)
    fields = []
    for i in range(0, len(observed), 32):
        part = jb.mb.subset(obs, slice(i, i + 32))
        batch = rb.pack(
            part, (np.zeros_like(part[2]),), np.zeros_like(part[-1]), model, cfg
        )
        features = {
            key: torch.from_numpy(np.ascontiguousarray(v)) for key, v in batch.items()
        }
        fields.append(net(features)[3].detach().numpy())
    signal = np.concatenate(fields)
    levels = jb.level(observed, model[1].mean())
    mean = np.empty_like(observed[:, 0])
    for a in np.unique(levels):
        keep = levels == a
        W = jb.operators(jb.augmented(model, a), True)[1]
        mean[keep] = jb.background_prediction(W, observed[keep], signal[keep])[1]
    return mean[:, 5:20, 5:20].reshape(-1)


def conservative(B, y, features):
    # Preserve the complex background as a skip connection. Ridge regularize
    # corrections on temporal innovations and an optional bubble reconstruction.
    X = B.numpy()
    fields = [X[:, :9] - X[:, 9:10], X[:, 10:] - X[:, 9:10]]
    if features is not None:
        fields.append((features - X[:, 9])[:, None])
    A = np.column_stack(fields).astype(complex)
    if y is None:
        return A
    return np.linalg.solve(
        A.conj().T @ A + len(y) * 0.02 * np.eye(A.shape[1]),
        A.conj().T @ (y.numpy() - X[:, 9]),
    )
