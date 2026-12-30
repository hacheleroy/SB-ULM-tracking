"""Local phase memory under coherent injections into measured ULMShare IQ."""

from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logit
from . import masked_iq as iq
from .ultra_bridge import classify


@dataclass
class Scene:
    pos: np.ndarray
    coef: np.ndarray
    error: np.ndarray
    hidden: np.ndarray
    noise: np.ndarray
    psf: np.ndarray


def atoms(psf, loc):
    """Bilinearly translated templates, cropped to the central 11 x 11 window."""
    grid = np.arange(-5, 6)
    rows, cols = np.meshgrid(grid, grid, indexing="ij")
    z, x = np.moveaxis(loc, -1, 0)
    i, j = np.floor(z).astype(int), np.floor(x).astype(int)
    u, v = z - i, x - j
    return sum(
        (a * b)[..., None]
        * psf[
            (rows.ravel() - i[..., None] - k) % 25,
            (cols.ravel() - j[..., None] - l) % 25,
        ]
        for k, a in enumerate([1 - u, u])
        for l, b in enumerate([1 - v, v])
    )


def prepare(root, code, start):
    movie = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    psf = np.zeros((25, 25), complex)
    psf[:9, :9] = iq.jb.hb.donors(movie[:48])["psf"]
    data = iq.tf.tiles(movie[start : start + 20]).reshape(-1, 10, 25, 25)[:, :9]
    return data, np.roll(psf, (-4, -4), axis=(0, 1))


def simulate(prepared, code, k, rate, seed):
    field, psf = prepared
    rng = np.random.default_rng(seed + 100 * code + k)
    n = len(field)
    t = np.arange(-4, 5)[None, :, None]
    offset = rng.uniform(-0.8, 0.8, (n, 1, k, 2))
    vel = rng.uniform(-0.6, 0.6, (n, 1, k, 2))
    acc = rng.normal(0, 0.045, (n, 1, k, 2))
    truth = offset + vel * t[..., None] + 0.5 * acc * t[..., None] ** 2
    z = rng.random((n, k)) < rate
    phase = (
        rng.uniform(-np.pi, np.pi, (n, 1, k))
        + t * rng.uniform(-0.42, 0.42, (n, 1, k))
        + rng.normal(0, 0.1, (n, 9, k))
    )
    phase = np.where(z[:, None], phase, rng.uniform(-np.pi, np.pi, phase.shape))
    amp = rng.uniform(4, 9, (n, 1, k)) * np.exp(rng.normal(0, 0.10, phase.shape))
    c = amp * np.exp(1j * phase)
    obs = field[:, :, 7:18, 7:18].reshape(n, 9, 121) + np.einsum(
        "ntk,ntkl->ntl", c, atoms(psf, truth)
    )
    # Only the six outer frames have fragment positions. The three middle
    # frames contain a field observation with no supplied localization.
    pos = truth[:, [0, 1, 2, 6, 7, 8]] + rng.normal(0, 0.27, (n, 6, k, 2))
    perm = rng.random((n, k)).argsort(1)
    pos[:, 3:] = np.take_along_axis(pos[:, 3:], perm[:, None, :, None], axis=2)
    A = atoms(psf, pos)
    gram = A.conj() @ A.swapaxes(-2, -1)
    inv = np.linalg.inv(gram + 0.25 * np.eye(k))
    coef = (inv @ A.conj() @ obs[:, [0, 1, 2, 6, 7, 8], :, None])[..., 0]
    rim = np.maximum(*np.abs(np.mgrid[-12:13, -12:13])) >= 10
    noise = np.maximum(
        1.0, np.median(abs(field[:, :, rim]) ** 2, axis=(1, 2)) / np.log(2)
    )
    error = np.diagonal(inv, axis1=-2, axis2=-1).real * noise[:, None, None]
    scene = Scene(pos, coef, error, obs[:, 3:6], noise, psf)
    return scene, dict(memory=z, order=perm.argsort(1), interior=truth[:, 3:6])


def unit(z):
    return z / (1e-8 + abs(z))


def trend(a):
    return unit(a[:, 1:] * a[:, :-1].conj()).mean(1)


def evidence(scene):
    # Prediction for each left fragment uses no future samples.
    a = scene.coef[:, :3]
    err = scene.error[:, :3].mean(1)
    u = trend(a)
    intensity = abs(a).mean(1)
    return np.stack(
        [
            np.ones_like(err),
            u.real,
            abs(u),
            u.real**2,
            abs(u.imag),
            np.log1p(err),
            np.log1p(intensity),
            abs(a).std(1) / (1 + intensity),
            u.real * np.log1p(err),
            u.real * abs(u),
        ],
        axis=-1,
    )


def fit(examples):
    x = np.concatenate([evidence(s).reshape(-1, 10) for s, _ in examples])
    y = np.concatenate([a["memory"].ravel() for _, a in examples])
    return classify(x, y)


def prior_shift(log_odds, other, steps=40):
    """Label shift with a uniform training prior and Beta(2,2) regularization."""
    q = 0.5
    for _ in range(steps):
        q = (1 + expit(other + logit(q)).sum()) / (2 + other.size)
    return expit(log_odds + logit(q)), q


def reliability(model, scene):
    s = evidence(scene) @ model
    # Keep both temporal clips from a tile together in a spatial fold.
    split = np.arange(len(s)) // 2 % 2
    adapted = np.empty_like(s)
    priors = []
    for i in (0, 1):
        adapted[split == i], q = prior_shift(s[split == i], s[split != i])
        priors.append(q)
    return expit(s), adapted, priors


def evaluate(probs, z):
    p = np.clip(probs, 1e-8, 1 - 1e-8)
    return dict(
        brier=((p - z) ** 2).mean(),
        nll=-np.log(np.where(z, p, 1 - p)).mean(),
        accuracy=((p > 0.5) == z).mean(),
        expected=p.mean(),
        actual=z.mean(),
    )


def native(root, code, model):
    """Phase forecast on magnitude-selected native chains, without synthetic IQ."""
    movie = iq.tf.split_movie(np.load(root / f"iq{iq.IDS.get(code,code)}.npy"))
    psf = iq.jb.hb.donors(movie[:48])["psf"]
    held = movie[48:]
    chains = iq.jb.hb.donors(held)["chains"]
    t, z, x = np.stack([a[:5] for a in chains]).transpose(2, 0, 1)

    def window(t, z, x, r):
        dz, dx = np.mgrid[-r : r + 1, -r : r + 1]
        return held[
            t[..., None, None], z[..., None, None] + dz, x[..., None, None] + dx
        ]

    crop = window(t, z, x, 4)
    power = (abs(psf) ** 2).sum() + 0.25
    c = (crop * psf.conj()).sum((-1, -2)) / power
    # Scale from the outer band of the three prefix images only.
    outer = window(t[:, :3], z[:, :3], x[:, :3], 9)
    rim = np.maximum(*np.abs(np.mgrid[-9:10, -9:10])) >= 7
    noise = np.maximum(
        1.0, np.median(abs(outer[:, :, rim]) ** 2, axis=(1, 2)) / np.log(2)
    )
    error = np.broadcast_to((noise / power)[:, None, None], (len(t), 3, 1))
    scene = Scene(None, c[:, :3, None], error, None, noise, psf)
    memory = expit(evidence(scene) @ model).ravel()
    step = trend(c[:, :3])
    forecast = unit(c[:, 2, None]) * unit(step[:, None]) ** np.array([1, 2])
    agreement = (forecast.conj() * unit(c[:, 3:])).real.mean(1)
    stats = {}
    for name, key in [
        ("learned", memory),
        ("magnitude", abs(c[:, :3]).mean(1)),
        ("coherence", abs(step)),
        ("slow_phase", step.real),
    ]:
        index = np.argsort(key)
        q = max(1, len(index) // 4)
        hi = agreement[index[-q:]].mean()
        lo = agreement[index[:q]].mean()
        stats[name] = dict(high=hi, low=lo, difference=hi - lo)
    return dict(chains=len(t), mean=agreement.mean(), scores=stats)


def simple_fit(examples):
    x = np.concatenate([evidence(s).reshape(-1, 10) for s, _ in examples])
    y = np.concatenate([a["memory"].ravel() for _, a in examples])
    return classify(x[:, :2], y)
