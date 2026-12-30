"""Finite path-space Schrödinger projection on configurations of two or three sources."""

from itertools import permutations
import numpy as np
from scipy.special import logsumexp
from . import local_memory as lm
from .decoy_transfer import mapping


def bridge(log_mass):
    """KL projection onto two equiprobable configurations on each side.

    Last two axes enumerate permutations and path samples. For a 2 x 2
    endpoint kernel, odds ratios are unchanged by the row and column scalings.
    """
    if log_mass.shape[1:3] != (2, 2):
        raise ValueError("Expected two endpoint configurations at each time")
    z = logsumexp(log_mass, axis=(-1, -2))
    r = 0.5 * (z[:, 0, 0] + z[:, 1, 1] - z[:, 0, 1] - z[:, 1, 0])
    diagonal = 0.5 * np.exp(-np.logaddexp(0, -r))
    off = 0.5 * np.exp(-np.logaddexp(0, r))
    joint = np.stack([diagonal, off, off, diagonal], axis=1).reshape(-1, 2, 2)
    return joint[..., None, None] * np.exp(log_mass - z[..., None, None])


def motion(pos, offset=0):
    """Pair potentials from the position and velocity of each fragment."""
    a = pos[:, :3]
    b = np.roll(pos[:, 3:], offset, axis=0)
    va = (a[:, 2] - a[:, 0]) / 2
    vb = (b[:, 2] - b[:, 0]) / 2
    slope = (b[:, None, 0] - a[:, 2, :, None]) / 4
    turn = va[:, :, None] - vb[:, None]
    drift = slope - 0.5 * (va[:, :, None] + vb[:, None])
    return -0.5 * ((turn / 0.38) ** 2 + (drift / 0.24) ** 2).sum(-1)


def adapt(scene):
    s = motion(scene.pos)
    n, k, _ = s.shape
    # The true fraction of edges is 1/k in a complete k-by-k assignment.
    # No identities or true locations are required to construct this control.
    result = np.empty_like(s)
    for group in (0, 1):
        ix = np.arange(n) // 2 % 2 == group
        # Only roll among the other spatial fold's scenes.
        other = scene.pos[~ix]
        null = np.concatenate([motion(other, h).ravel() for h in (7, 19, 31)])
        adjust, _ = mapping(s[~ix].ravel(), null, 1 - 1 / k)
        result[ix] = 0.5 * (s[ix] + adjust(s[ix]))
    return s, result


def sample_paths(pos, perm, rng, draws):
    n, _, k, _ = pos.shape
    # Symmetric quadrature of noisy left and right sets, not 2^k independent labels.
    d = rng.normal(0, 0.20, (n, 2, k, 2))
    a = pos[:, 2, None] + np.stack([d[:, 0], -d[:, 0]], axis=1)
    b = pos[:, 3, None] + np.stack([d[:, 1], -d[:, 1]], axis=1)
    a = a[:, :, None, None]
    b = b[:, None, :, perm]
    t = np.arange(1, 4)
    u = t[:, None, None] / 4
    centre = (1 - u) * a[..., None, :, :] + u * b[..., None, :, :]
    C = np.minimum.outer(t, t) - np.outer(t, t) / 4
    noise = rng.normal(size=(n, draws // 2, 3, k, 2))
    residual = 0.23 * np.einsum("st,ndtki->ndski", np.linalg.cholesky(C), noise)
    residual = np.concatenate([residual, -residual], axis=1)
    # Shared antithetic samples reduce spurious permutation preferences.
    paths = centre[:, :, :, :, None] + residual[:, None, None, None]
    v = (pos[:, 2] - pos[:, 0]) / 2
    w = (pos[:, 5] - pos[:, 3]) / 2
    speed = 0.5 * (v[:, None] + w[:, perm])
    cost = -0.5 * (((b - a - 4 * speed[:, None, None]) / 0.96) ** 2).sum((-1, -2))
    return paths, cost


def prediction(scene, perm, p):
    # Average phase forecasts from both sides under persistent memory.
    a, b = scene.coef[:, :3], scene.coef[:, 3:]

    def forward(x):
        slope = lm.unit(lm.trend(x))
        amp = np.minimum(abs(x).mean(1), 10)
        return (
            amp[:, None]
            * lm.unit(x[:, -1])[:, None]
            * slope[:, None] ** np.arange(1, 4)[None, :, None]
        )

    l, r = forward(a), forward(b[:, ::-1])[:, ::-1]
    r = r[:, :, perm].transpose(0, 2, 1, 3)
    persistent = (l[:, None] + r) / 2
    prob = p[:, None, None, :]
    # Moment match a zero-mean random-phase component and an uncertain
    # coherent forecast. Approximate source power by a pooled spatial variance.
    power = 0.5 * (abs(l[:, None]) ** 2 + abs(r) ** 2)
    extra = (
        (1 - prob) * power
        + prob * (1 - prob) * abs(persistent) ** 2
        + prob * (0.20 * power + 0.25 * abs(l[:, None] - r) ** 2)
    )
    err = scene.error.mean((1, 2))
    variance = (
        scene.noise[:, None, None]
        + err[:, None, None]
        + extra.sum(-1) / scene.coef.shape[-1]
    )
    return prob * persistent, variance, extra, scene.noise + err


def marginal_gain(matched, gram, c, extra, noise):
    """Marginal complex Gaussian log ratio using only K x K systems.

    A has PSF-normalized columns. matched=A* y, gram=A* A. Integrate
    independent amplitude errors with variances extra, retaining spatial
    correlations in noise I + A diag(extra) A*.
    """
    projection = (gram @ c[..., None])[..., 0]
    delta = matched - projection
    base = (c.conj() * (2 * matched - projection)).real.sum(-1) / noise
    scale = np.sqrt(extra / noise[..., None])
    h = scale[..., None] * gram * scale[..., None, :] + np.eye(c.shape[-1])
    b = scale * delta
    correction = (b.conj() * np.linalg.solve(h, b[..., None])[..., 0]).real.sum(
        -1
    ) / noise
    return base + correction - np.linalg.slogdet(h)[1]


def field_scores(scene, paths, perm, probs):
    # Sufficient statistics of the coherent sum. Keep all source cross terms.
    out = {key: [] for key in [*probs, "rotated"]}
    lowrank = {key: [] for key in out}
    power = (abs(scene.psf) ** 2).sum()
    forecasts = {key: prediction(scene, perm, p) for key, p in probs.items()}
    for start in range(0, len(paths), 8):
        sl = slice(start, start + 8)
        A = lm.atoms(scene.psf, paths[sl])
        matched = np.einsum("bijdutkl,btl->bijdutk", A.conj(), scene.hidden[sl]) / power
        gram = (A.conj() @ A.swapaxes(-2, -1)) / power
        for key in out:
            coeff, variance, extra, noise = forecasts[
                "adapt" if key == "rotated" else key
            ]
            c = coeff[sl, None, None, :, None]
            if key == "rotated":
                c = c * np.array([1j, -1, -1j])[:, None]
            score = marginal_gain(
                matched,
                gram,
                c,
                extra[sl, None, None, :, None],
                noise[sl, None, None, None, None, None],
            )
            lowrank[key].append(score.sum(-1))
            # Up to a common baseline, a variance-scaled log likelihood
            # ratio against zero field at the same uncertainty.
            sq = (c.conj()[..., None, :] @ gram @ c[..., None])[..., 0, 0].real
            gain = 2 * (c.conj() * matched).sum(-1).real - sq
            out[key].append((gain / variance[sl, None, None, :, None]).sum(-1))
    out.update({"cov_" + key: v for key, v in lowrank.items()})
    return {key: np.concatenate(x) for key, x in out.items()}


def kernel(scene, model, seed, draws=4):
    if draws < 2 or draws % 2:
        raise ValueError("Use an even positive antithetic sample count")
    rng = np.random.default_rng(seed)
    n, _, k = scene.coef.shape
    perm = np.array(list(permutations(range(k))))
    path, transition = sample_paths(scene.pos, perm, rng, draws)
    frozen, calibrated = adapt(scene)
    memory, adapted, prior = lm.reliability(model[0], scene)
    simple = lm.expit(lm.evidence(scene)[..., :2] @ model[1])
    probs = dict(
        constant=np.full_like(memory, 0.5), local=memory, adapt=adapted, simple=simple
    )
    scores = field_scores(scene, path, perm, probs)
    # Replace the nominal displacement term by the endpoint-specific value.
    v = (scene.pos[:, 2] - scene.pos[:, 0]) / 2
    w = (scene.pos[:, 5] - scene.pos[:, 3]) / 2
    delta = (scene.pos[:, None, 3] - scene.pos[:, 2, :, None]) - 2 * (
        v[:, :, None] + w[:, None]
    )

    def energy(edges):
        adjust = edges + 0.5 * ((delta / 0.96) ** 2).sum(-1)
        return (transition + adjust[:, np.arange(k), perm].sum(-1)[:, None, None, :])[
            ..., None
        ]

    return (
        path,
        perm,
        energy(frozen),
        energy(calibrated),
        scores,
        memory,
        adapted,
        prior,
    )


def temperatures(examples, model):
    # Select two scales using only the separate validation animal.
    from scipy.optimize import minimize_scalar

    data = []
    for i, (scene, y) in enumerate(examples):
        _, perm, base, _, f, *_ = kernel(scene, model, 98300 + i)
        correct = (perm == y["order"][:, None]).all(-1)
        data.append((base, f, correct))

    def nll(alpha, beta, key="local"):
        out = []
        for motion_score, signal, hit in data:
            p = bridge(alpha * motion_score + beta * signal[key]).sum((1, 2, 4))
            out.append(-np.log(np.maximum(p[hit], 1.0e-30)).mean())
        return np.mean(out)

    def minimize(fun):
        fit = minimize_scalar(fun, bounds=(0.0, 3.0), method="bounded")
        return float(min([0.0, fit.x, 3.0], key=fun))

    alpha = minimize(lambda a: nll(a, 0))
    beta = minimize(lambda b: nll(alpha, b))
    cov = minimize(lambda b: nll(alpha, b, "cov_local"))
    return dict(
        covariance=cov,
        validation_cov=nll(alpha, cov, "cov_local"),
        motion=alpha,
        field=beta,
        validation_motion=nll(alpha, 0),
        validation_local=nll(alpha, beta),
    )


def sampler(weights, path, perm, rng):
    """One complete joint assignment and its three interior knots per scene."""
    flat = weights.reshape(len(weights), -1)
    idx = (np.cumsum(flat, axis=1) < rng.random((len(flat), 1))).sum(1)
    a, b, j, u = np.unravel_index(idx.clip(max=flat.shape[1] - 1), weights.shape[1:])
    return perm[j], path[np.arange(len(path)), a, b, j, u]


def infer(scene, model, seed, temper, draws=4):
    path, perm, base, adjusted, field, memory, adapted, prior = kernel(
        scene, model, seed, draws
    )
    a, b = temper["motion"], temper["covariance"]
    zero = np.zeros(draws)
    result = {}
    for name, z in [
        ("motion", a * base + zero),
        ("calibrated", a * adjusted + zero),
        ("constant", a * base + b * field["cov_constant"]),
        ("simple", a * base + b * field["cov_simple"]),
        ("local", a * base + b * field["cov_local"]),
        ("shift", a * base + b * field["cov_adapt"]),
        ("joint", a * adjusted + b * field["cov_adapt"]),
        ("rotated", a * adjusted + b * field["cov_rotated"]),
        ("unscaled", adjusted + field["adapt"]),
        ("scalar", a * base + temper["field"] * field["local"]),
        ("unit_covariance", a * adjusted + field["cov_adapt"]),
    ]:
        weights = bridge(z)
        law = weights.sum((1, 2, 4))
        mean = np.einsum("bijdu,bijdutkc->btkc", weights, path)
        result[name] = (law, mean)
    return result, perm, memory, adapted, prior


def score(result, perm, target):
    out = {}
    k = perm.shape[1]
    truth = target["order"]
    correct = (truth[:, None, :] == perm).all(-1)
    assert np.all(correct.sum(1) == 1)
    for name, (p, mean) in result.items():
        edge = np.einsum("bp,pij->bij", p, np.eye(k)[perm])
        out[name] = dict(
            joint_accuracy=correct[np.arange(len(p)), p.argmax(1)].mean(),
            accuracy=(edge.argmax(2) == truth).mean(),
            nll=-np.log(np.maximum(p[correct], 1.0e-30)).mean(),
            brier=((edge - np.eye(k)[truth]) ** 2).sum(-1).mean(),
            mse=((mean - target["interior"]) ** 2).sum(-1).mean(),
        )
    return out
