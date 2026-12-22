"""Learn an offline proposal and audit all 6**4 assignments of three bubbles."""
from itertools import permutations
import json
from pathlib import Path
from time import process_time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

from .learned_proposal import F, Q
from .simulation import MultiSlotCrossingConfig, simulate_multislot_crossing

PERMS = np.array(list(permutations(range(3))))
OUT = Path("results/three_bubbles")


def scenes(start, n, sigma):
    config = MultiSlotCrossingConfig(localization_std=sigma, central_separation=.12)
    return np.array([simulate_multislot_crossing(config, seed=i)[1].detections
                     for i in range(start, start+n)])


def score(obs, mean, variance):
    return -.5*np.square(obs-mean).sum(axis=(-1, -2))/variance


def update(state, cov, data, t, noise, horizon):
    """Expand every prefix over the six competing assignments at this step."""
    pred = np.einsum("ij,...jkl->...ikl", F, state)
    cov = F@cov@F.T+Q
    s = cov[0, 0]+noise
    gain = cov[:, 0]/s
    cov = cov-np.outer(gain, cov[0])
    obs = data[:, t][:, None, PERMS]
    mean = pred[:, :, None, 0]
    after = pred[:, :, None]+gain[:, None, None]*(obs-mean)[..., None, :, :]
    features = [score(obs, mean, s)]
    future_cov = cov
    for lag in range(1, horizon+1):
        if t+lag >= data.shape[1]:
            features.append(np.zeros_like(features[0]))
            continue
        future_cov = F@future_cov@F.T+Q
        pos = after[..., 0, :, :]+lag*after[..., 1, :, :]
        z = data[:, t+lag][:, None, None, PERMS]
        ll = score(z, pos[..., None, :, :], future_cov[0, 0]+noise)
        features.append(logsumexp(ll, axis=-1))
    return after, cov, np.stack(features, axis=-1)


def run(data, sigma, weights=None, draws=32, seed=1, weighted=False):
    """With no weights enumerate, otherwise sample complete paths with replacement."""
    n, frames = data.shape[:2]
    if weights is None and frames > 6:
        raise ValueError("Too many exact paths")
    rng = np.random.default_rng(seed)
    horizon = 2 if weights is None else len(weights)-1
    state = np.stack([data[:, 0], np.zeros_like(data[:, 0])], axis=1)[:, None]
    cov = np.diag([sigma**2, .6**2])
    features = []
    target = np.zeros((n, 1))
    index = np.zeros((n, draws), dtype=int)
    log_weight = np.zeros((n, draws))
    for t in range(1, frames):
        after, cov, x = update(state, cov, data, t, sigma**2, horizon)
        if weights is None:
            features.append(x)
            target = (target[..., None]+x[..., 0]).reshape(n, -1)
            state = after.reshape(n, -1, 2, 3, 2)
        else:
            log_choice = log_softmax(x@weights, axis=-1)
            cdf = np.exp(log_choice).cumsum(axis=-1)
            choice = (rng.random((n, draws, 1)) > cdf[..., :-1]).sum(axis=-1)
            key = (np.arange(n)[:, None], 0 if t == 1 else np.arange(draws), choice)
            if weighted:
                log_weight += x[..., 0][key]-log_choice[key]
            state = after[key]
            index = index*6+choice
    if weights is None:
        return log_softmax(target, axis=1), features
    if weighted:
        return index, softmax(log_weight, axis=1)
    return index


def budget_check(data, sigma, w, target):
    """Pilot independent scenes to target 0.5 ms per scene, then freeze the draw count."""
    pilot = scenes(93000, 64, sigma)
    frames = data.shape[1]-1
    def estimate(batch, draws, seed):
        idx, mass = run(batch, sigma, w, draws, seed, weighted=True)
        return np.stack([np.sum(mass[..., None]*((idx[..., None]//(6**t)) % 6 == np.arange(6)),
                                axis=1) for t in range(frames)], axis=1)
    def measure(batch, draws, seed):
        start = process_time()
        result = estimate(batch, draws, seed)
        return 1000*(process_time()-start)/len(batch), result
    trials = [8, 16, 24, 32, 48, 64, 96, 128]
    cost = [np.median([measure(pilot, k, j)[0] for j in range(3)]) for k in trials]
    draws = trials[np.argmin(np.abs(np.array(cost)-.5))]
    ref = np.stack([target.reshape(len(data), -1, 6, 6**t).sum(axis=(1, 3))
                    for t in range(frames)], axis=1)
    times, errors = [], []
    for seed in range(12, 17):
        cpu, marg = measure(data, draws, seed)
        times.append(cpu)
        errors.append(.5*np.abs(ref-marg).sum(axis=2).mean())
    return dict(draws=draws, actual_ms=np.median(times), mean_frame_tv=float(np.mean(errors)))


def fit(logp, features):
    # Aggregate teacher probability into prefix/next-assignment training examples.
    rows, labels = [], []
    for x in features:
        mass = np.exp(logp).reshape(*x.shape[:-1], -1).sum(axis=-1)
        keep = mass.sum(axis=-1) > 1e-14
        rows.append(x[keep])
        labels.append(mass[keep])
    design = np.concatenate(rows)
    y = np.concatenate(labels)/len(logp)

    def loss(w):
        logits = log_softmax(design@w, axis=-1)
        diff = np.exp(logits)*y.sum(axis=1, keepdims=True)-y
        return -np.sum(y*logits), np.einsum("ij,ijk->k", diff, design)

    result = minimize(loss, [1., 1., 0.], jac=True, tol=1e-8)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def proposal(features, weights):
    logq = np.zeros((len(features[0]), 1))
    for x in features:
        logits = x[..., :len(weights)]@weights
        logq = (logq[..., None]+log_softmax(logits, axis=-1)).reshape(len(x), -1)
    return logq


def audit(data, sigma, models):
    lp, features = run(data, sigma)
    p = np.exp(lp)
    report = {}
    for name, w in models.items():
        lq = proposal(features, w)
        q = np.exp(lq)
        np.testing.assert_allclose(q.sum(axis=1), 1., atol=1e-11)
        tv = .5*np.abs(p-q).sum(axis=1)
        # Population importance efficiency for normalized p and q.
        ess = np.exp(-logsumexp(2*lp-lq, axis=1))
        times = []
        for seed in range(6):
            start = process_time()
            samples = run(data, sigma, w, draws=32, seed=seed)
            times.append(1000*(process_time()-start)/len(data))
        row = np.arange(len(data))[:, None]
        lw = lp[row, samples]-lq[row, samples]
        realized = 1/np.sum(softmax(lw, axis=1)**2, axis=1)
        report[name] = dict(budget=budget_check(data, sigma, w, p), tv=tv.mean(), median_ess_fraction=np.median(ess),
                            mean_sample_ess=realized.mean(),
                            mass32=np.sum(p*(1-(1-q)**32), axis=1).mean(),
                            cpu_ms_per_scene=np.median(times[1:]))
    return report


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    start = process_time()
    w = fit(*run(scenes(90100, 256, .12), .12))
    results = dict(training_cpu_s=process_time()-start, learned_weights=w.tolist())
    models = {"Local": [1.], "One step": [1., 1.], "Equal": [1., .5, .5], "Learned": w}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    for i, sigma in enumerate([.12, .24]):
        scores = audit(scenes(91100, 256, sigma), sigma, models)
        results[str(sigma)] = scores
        for ax, metric, title in zip(axes, ["tv", "median_ess_fraction", "cpu_ms_per_scene"],
                                     ["Mean total variation", "Median ESS fraction", "CPU ms / 32 paths"]):
            ax.bar(np.arange(4)+(i-.5)*.38, [r[metric] for r in scores.values()],
                   width=.38, label=f"SD {sigma}", color=["#167d80", "#d87a40"][i])
            ax.set_xticks(range(4), models.keys(), rotation=25, ha="right")
            ax.set_title(title)
    axes[0].legend()
    fig.savefig(OUT/"three.png", dpi=150)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
