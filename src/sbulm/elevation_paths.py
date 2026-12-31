"""Joint two-source likelihood on moving matrix steering vectors, dimensions in mm."""

import json, sys
import numpy as np
from scipy.special import softmax
from .flow_ranges import PhantomReader
from .retention_law import OUT

TIME = np.linspace(-1, 1, 13)
SNR = 10.0
N = 1024


def geometry(folder):
    import h5py, hdf5plugin

    with h5py.File(PhantomReader(folder), "r") as f:
        e = f["probe/probe_geometry"][()].astype(float) * 1000
        s = f["tracks/track_0/scan"]
        wavelength = (
            1000 * s["sound_speed"][()].item() / s["center_frequency"][()].item()
        )
    return e, wavelength


def dictionary():
    # Each labelled source has its own intercept and slope. At the crossing,
    # the two unordered lateral observations are identical under both routings.
    a, v = np.meshgrid(np.linspace(-2, 2, 5), [-1.4, 0, 1.4])
    paths = a.ravel()[:, None] + v.ravel()[:, None] * TIME
    i, j, k = np.indices((len(paths), len(paths), 2)).reshape(3, -1)
    return np.stack([paths[i], paths[j]], axis=-1), k


def lateral(k):
    x = np.where(k[:, None] == 0, 3 * TIME, -3 * abs(TIME))
    return np.stack((x, -x), axis=-1)


def partitions(e, name):
    if name == "horizontal":
        return (e[:, 0] > 0).astype(int)
    if name == "halves":
        return (e[:, 1] > 0).astype(int)
    if name in ("strips_x", "strips_y"):
        v = e[:, int(name == "strips_y")]
        return np.argsort(np.argsort(v, kind="stable")) // (len(v) // 8)
    if name == "matrix":
        return 4 * (e[:, 0] > 0) + np.searchsorted([-4, 0, 4], e[:, 1])
    raise ValueError(name)


def response(e, wavelength, x, y, labels, depth=78.0):
    # Phase relative to central focus. The common transmit phase is part of
    # the circular source amplitude. White element noise after normalization.
    ref = np.sqrt(depth**2 + (e[:, :2] ** 2).sum(1))
    masks = np.eye(labels.max() + 1)[labels]
    w = masks / np.sqrt(len(e) * masks.sum(0))
    z = []
    for a, b in zip(np.array_split(x, 8), np.array_split(y, 8)):
        r = np.sqrt(
            (a[..., None] - e[:, 0]) ** 2 + (b[..., None] - e[:, 1]) ** 2 + depth**2
        )
        z.append(np.exp(2j * np.pi * (ref - r) / wavelength) @ w)
    return np.concatenate(z).swapaxes(-1, -2)


def observations(h, amp, noise):
    return (h @ amp[..., None])[..., 0] + noise


def likelihood(h, iq, power=SNR):
    # Integrate independent circular amplitudes before comparing both paths.
    cov = power * (h @ h.conj().swapaxes(-1, -2)) + np.eye(h.shape[-2])
    logdet = np.linalg.slogdet(cov)[1].sum(-1)
    inv = np.linalg.inv(cov)
    gram = iq.conj()[..., None] * iq[..., None, :]
    return -(gram.reshape(len(iq), -1) @ inv.reshape(len(h), -1).T).real - logdet


def envelope(post, paths, truth):
    mean = (post @ paths.reshape(len(paths), -1)).reshape(truth.shape)
    spread = (post @ (paths**2).reshape(len(paths), -1)).reshape(truth.shape) - mean**2
    scale = np.sqrt(np.maximum(spread, 0) + 0.3**2)
    score = np.max(abs(truth - mean) / scale, (1, 2))
    return score, scale


def summary(logp, labels, paths, truth, y):
    post = softmax(logp, axis=1)
    prob = post @ labels
    estimate = (post @ paths.reshape(len(paths), -1)).reshape(y.shape)
    # Discrete equal-tail intervals at the central crossing.
    grid = np.unique(paths[:, 6])
    marginal = np.stack(
        [post @ (paths[:, 6] == v).astype(float) for v in grid], axis=-1
    )
    cdf = np.cumsum(marginal, axis=-1)
    lo, hi = [grid[(cdf < q).sum(-1)] for q in (0.05, 0.95)]
    err = estimate - y
    return dict(
        accuracy=float(
            np.mean(np.where(abs(prob - 0.5) < 1e-9, 0.5, (prob > 0.5) == truth))
        ),
        brier=float(np.mean((prob - truth) ** 2)),
        mae=float(abs(err).mean()),
        central_rmse=float(np.sqrt(np.mean(err[:, 6] ** 2))),
        coverage=float(np.mean((lo <= y[:, 6]) & (hi >= y[:, 6]))),
        width=float(np.mean(hi - lo)),
        by_frame=abs(err).mean((0, 2)).tolist(),
        mean_confidence=float(np.maximum(prob, 1 - prob).mean()),
        sample=dict(
            truth=int(truth[0]),
            prob=float(prob[0]),
            elevation=y[0].tolist(),
            estimate=estimate[0].tolist(),
        ),
    )


def run(folder):
    e, wl = geometry(folder)
    y, k = dictionary()
    x = lateral(k)
    rng = np.random.default_rng(126)
    idx = rng.integers(len(y), size=N)
    truth = k[idx]

    def circular(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    amp = np.sqrt(SNR) * circular((N, len(TIME), 2))
    noise = circular((N, len(TIME), 8))
    shift = rng.uniform(-0.4, 0.4, (N, 1, 2))
    bend = rng.uniform(-0.55, 0.55, (N, 1, 2))
    ytest = y[idx] + shift + bend * (1 - TIME[None, :, None] ** 2)
    xtest = x[idx] + rng.normal(0, 0.22, x[idx].shape)
    cal = np.random.default_rng(12601)
    # Independent curved scenes calibrate a simultaneous band for both paths.
    nc = 512
    ci = cal.integers(len(y), size=nc)
    cy = (
        y[ci]
        + cal.uniform(-0.4, 0.4, (nc, 1, 2))
        + cal.uniform(-0.55, 0.55, (nc, 1, 2)) * (1 - TIME[None, :, None] ** 2)
    )
    cx = x[ci] + cal.normal(0, 0.22, x[ci].shape)
    result = dict(n=N, time=TIME.tolist(), wavelength=wl, conditions={})
    for name in ["horizontal", "halves", "strips_x", "strips_y", "matrix"]:
        labels = partitions(e, name)
        h = response(e, wl, x, y, labels)
        hs = response(e, wl, xtest, ytest, labels)
        eps = noise[:, :, : h.shape[-2]]
        for key, model, yt in [("matched", h[idx], y[idx]), ("curved", hs, ytest)]:
            iq = observations(model, amp, eps)
            z = summary(likelihood(h, iq), k, y, truth, yt)
            result["conditions"].setdefault(key, {})[name] = z
            print(
                name,
                key,
                [round(z[a], 4) for a in ("accuracy", "brier", "mae", "coverage")],
                flush=True,
            )
        if name == "matrix":
            hc = response(e, wl, cx, cy, labels)
            sample = observations(
                hc, np.sqrt(SNR) * circular(cy.shape), circular((nc, len(TIME), 8))
            )
            scores, _ = envelope(softmax(likelihood(h, sample), axis=1), y, cy)
            q = np.sort(scores)[int(np.ceil(0.9 * (nc + 1))) - 1]

            def band(iq):
                s, scale = envelope(softmax(likelihood(h, iq), axis=1), y, ytest)
                return dict(
                    calibration_n=nc,
                    q=float(q),
                    simultaneous=float(np.mean(s <= q)),
                    mean_width=float(2 * q * scale.mean()),
                )

            result["conditions"]["curved"][name]["band"] = band(iq)
            # Random channel offsets stay constant throughout each sequence.
            phase = rng.normal(0, 0.5, (N, 1, h.shape[-2]))
            signal = observations(hs, amp, 0)
            iq = signal * np.exp(1j * phase) + eps
            ref = np.sqrt(SNR / h.shape[-2]) * np.exp(1j * phase) + circular(
                (N, 8, h.shape[-2])
            )
            corr = np.exp(-1j * np.angle(ref.mean(1, keepdims=True)))
            for key, a in [("drift", iq), ("reference", iq * corr)]:
                result["conditions"][key] = {
                    name: summary(likelihood(h, a), k, y, truth, ytest)
                }
                result["conditions"][key][name]["band"] = band(a)
    (OUT / "elevation_paths.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
