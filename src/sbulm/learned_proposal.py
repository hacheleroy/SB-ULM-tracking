"""Distil an enumerable two-bubble posterior into sequential assignment probabilities.

Unit time steps, fixed first-frame labels, identical independent Kalman models.
A proposal may inspect future *unordered* detections. No reference IDs are used.
"""
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp, softmax

from .simulation import CrossingConfig, simulate_crossing

OUT = Path("results/learned_proposal")
F = np.array([[1., 1.], [0., 1.]])
Q = .08**2 * np.array([[.25, .5], [.5, 1.]])
HORIZON = 3


def predict(state, cov):
    return F @ state, F @ cov @ F.T + Q


def score(diff, mean, variance):
    # Each track has innovation variance S. The difference has variance 2S.
    return -np.sum((diff-mean)**2, axis=-1)/(4*variance)


def step(state, cov, delta, t, noise):
    """Return conditional log odds features, exact score and possible next states."""
    pred, cov = predict(state, cov)
    s = cov[0, 0]+noise
    gain = cov[:, 0]/s
    updated = cov - np.outer(gain, cov[0])
    positive, negative = delta[..., t, :], -delta[..., t, :]
    center = pred[..., 0, :]
    plus = pred + gain[:, None]*(positive-center)[..., None, :]
    minus = pred + gain[:, None]*(negative-center)[..., None, :]
    lp = score(positive, center, s)
    lm = score(negative, center, s)
    features = [lp-lm]
    a, b, c = plus, minus, updated
    for lag in range(1, HORIZON+1):
        if t+lag >= delta.shape[-2]:
            features.append(np.zeros_like(lp))
            continue
        a, _ = predict(a, c)
        b, c = predict(b, c)
        v = c[0, 0]+noise
        future = delta[..., t+lag, :]

        def unordered(mean):
            return np.logaddexp(score(future, mean, v), score(-future, mean, v))

        features.append(unordered(a[..., 0, :])-unordered(b[..., 0, :]))
    return np.stack(features, axis=-1), lp, lm, plus, minus, updated


def run(delta, sigma, *, weights=None, draws=None, rng=None, prefixes=False):
    """Enumerate all paths for auditing, or draw paths without expanding a tree.

    delta has shape (scenes, frames, 2). A positive sign assigns detection zero
    to track zero. The first sign is fixed and omitted from returned paths.
    """
    if sigma <= 0:
        raise ValueError("Positive localization noise required")
    batch, frames, _ = delta.shape
    if draws is None:
        if frames > 13:
            raise ValueError("Use sampling for long sequences")
        signs = np.array(list(product([1, -1], repeat=frames-1)))
        paths = np.broadcast_to(signs, (batch, *signs.shape))
    else:
        if rng is None or weights is None or draws < 1:
            raise ValueError("Sampling requires positive draws, weights and an RNG")
        paths = np.empty((batch, draws, frames-1), dtype=int)
    delta = delta[:, None]
    state = np.stack([delta[..., 0, :], np.zeros_like(delta[..., 0, :])], axis=-2)
    cov = np.diag([sigma**2, .6**2])
    log_target = np.zeros(paths.shape[:2])
    signed = []
    cumulative = []
    for t in range(1, frames):
        x, lp, lm, plus, minus, cov = step(state, cov, delta, t, sigma**2)
        sign = paths[..., t-1]
        if draws is not None:
            sign[:] = np.where(rng.random(sign.shape) < expit(x@weights), 1, -1)
        signed.append(sign[..., None]*x)
        log_target += np.where(sign > 0, lp, lm)
        if prefixes:
            cumulative.append(log_target.copy())
        state = np.where((sign > 0)[..., None, None], plus, minus)
    scores = np.stack(cumulative, axis=-1) if prefixes else log_target
    return paths, scores, np.stack(signed, axis=-2)


def exact_lookahead(cumulative, horizon):
    """Audit-only conditional probabilities from prefix scores in binary order."""
    batch, count, steps = cumulative.shape
    log_q = np.zeros((batch, count))
    for t in range(steps):
        end = min(t+horizon, steps-1)
        # Repeated suffixes contribute an identical multiplicity to both choices.
        blocks = cumulative[:, :, end].reshape(batch, 2**t, 2, -1)
        lp = logsumexp(blocks, axis=-1, keepdims=True)
        cond = lp - logsumexp(lp, axis=2, keepdims=True)
        log_q += np.broadcast_to(cond, blocks.shape).reshape(batch, count)
    return np.exp(log_q)


def scenes(start, count, sigma):
    config = CrossingConfig(localization_std=sigma)
    detections = [simulate_crossing(config, seed=i)[1].detections
                  for i in range(start, start+count)]
    d = np.asarray(detections)
    return d[:, :, 0]-d[:, :, 1]


def fit(x, target):
    """Minimize forward KL up to the constant entropy of the teacher."""
    mass = np.broadcast_to(target[..., None], x.shape[:-1]).ravel()/len(x)
    keep = mass > 1e-16
    x = x.reshape(-1, x.shape[-1])[keep]
    mass = mass[keep]

    def objective(w):
        logits = x@w
        return -mass@log_expit(logits), -(mass*expit(-logits))@x

    result = minimize(objective, [1., 0., 0., 0.], jac=True, method="BFGS", tol=1e-8)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def audit(delta, sigma, weights):
    _, cumulative, x = run(delta, sigma, prefixes=True)
    p = softmax(cumulative[..., -1], axis=1)
    results = {}
    tv = {}
    proposals = {name: np.exp(log_expit(x@w).sum(axis=-1)) for name, w in weights.items()}
    proposals["joint_three"] = exact_lookahead(cumulative, HORIZON)
    for name, q in proposals.items():
        np.testing.assert_allclose(q.sum(axis=1), 1., atol=1e-11, rtol=0.)
        tv[name] = np.abs(p-q).sum(axis=1)/2
        results[name] = dict(mean_tv=tv[name].mean(), p90_tv=np.quantile(tv[name], .9),
                             expected_mass_8=np.mean(np.sum(p*(1-(1-q)**8), axis=1)))
    idx = np.random.default_rng(413).integers(len(p), size=(2000, len(p)))
    for name in ("local", "one_step", "equal_average", "joint_three"):
        change = tv["learned"]-tv[name]
        results["delta_tv_vs_"+name] = dict(
            mean=change.mean(), ci95=np.quantile(change[idx].mean(axis=1), [.025, .975]).tolist())
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sigma = .075
    _, log_target, x = run(scenes(45100, 512, sigma), sigma)
    w = fit(x, softmax(log_target, axis=1))
    weights = {"local": [1., 0., 0., 0.], "one_step": [1., 1., 0., 0.],
               "equal_average": [1., 1./3, 1./3, 1./3], "learned": w.tolist()}
    results = dict(training_scenes=512, test_scenes_per_level=512, weights=weights)
    for noise in (.075, .15):
        results[str(noise)] = audit(scenes(46100, 512, noise), noise, weights)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
