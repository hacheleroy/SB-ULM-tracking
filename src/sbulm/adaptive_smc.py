"""Neural lookahead inside a resampling particle filter for three detections."""
import json
from pathlib import Path
from time import process_time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logsumexp, softmax

from .three_bubbles import F, Q, PERMS, run, scenes, score, update

OUT = Path("results/adaptive_smc")
METHODS = ["Local", "One step", "Entropy", "Neural", "Adaptive"]


def features(logits, data, t, sigma, var):
    """Only cheap information available before expanding the next frame."""
    p = softmax(logits, axis=-1)
    entropy = -np.sum(p*np.log(p+1e-100), axis=-1)
    gap = np.sort(p, axis=-1)
    z = data[:, t]
    closest = np.linalg.norm(z-np.roll(z, 1, axis=1), axis=-1).min(axis=1)
    return np.column_stack([entropy, gap[:, -1]-gap[:, -2], np.minimum(closest/sigma, 8)/4,
                            np.full(len(z), np.sqrt(var)/sigma),
                            np.full(len(z), t/(data.shape[1]-1))])


def gate(x, theta):
    hidden = np.tanh(x@theta[:40].reshape(5, 8)+theta[40:48])
    return 1.5*expit(hidden@theta[48:56]+theta[-1]), hidden


def objective(theta, x, local, future, target):
    alpha, h = gate(x, theta)
    lp = log_softmax(local+alpha[:, None]*future, axis=1)
    g = ((np.exp(lp)*target.sum(axis=1, keepdims=True)-target)*future).sum(axis=1)
    g *= alpha*(1-alpha/1.5)
    dh = g[:, None]*theta[48:56]*(1-h*h)
    grad = np.r_[(x.T@dh).ravel(), dh.sum(0), h.T@g, g.sum()]
    return -np.sum(target*lp)+.0001*(theta@theta), grad+.0002*theta


def fit(data, sigma):
    lp, xs = run(data, sigma)
    rows = []
    cov = np.diag([sigma**2, .6**2])
    for t, f in enumerate(xs[:-1], 1):
        cov = F@cov@F.T+Q
        var = cov[0, 0]
        cov -= np.outer(cov[:, 0], cov[0])/(var+sigma**2)
        mass = np.exp(lp).reshape(len(data), f.shape[1], 6, -1).sum(axis=-1)
        i, j = np.where(mass.sum(axis=-1) > 1e-12)
        local, future = f[i, j, :, :2].transpose(2, 0, 1)
        x = features(local, data[i], t, sigma, var)
        rows.append((x, local, future, mass[i, j]/len(data)))
    args = tuple(np.concatenate(a) for a in zip(*rows))
    opt = minimize(objective, np.random.default_rng(77).normal(0, .2, 57), args=args,
                   jac=True, method="L-BFGS-B", options={"maxiter": 500})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def systematic(weights, rng):
    n = weights.shape[1]
    points = (np.arange(n)+rng.random((len(weights), 1)))/n
    return np.array([np.searchsorted(cdf, u).clip(max=n-1)
                     for cdf, u in zip(weights.cumsum(1), points)])


def smc(data, sigma, theta, method, count, seed, threshold=.5, resample=True):
    """Use a normalized q at each step and keep the exact local potential in p/q."""
    rng = np.random.default_rng(seed)
    n, frames = data.shape[:2]
    state = np.stack([data[:, 0], np.zeros_like(data[:, 0])], axis=1)
    cov = np.diag([sigma**2, .6**2])
    paths = np.zeros((n, count), dtype=np.int64)
    logw = np.zeros((n, count))
    chosen = total = events = 0
    for t in range(1, frames):
        # Particles with identical prefixes share all six candidate evaluations.
        keys = paths+np.arange(n)[:, None]*6**(t-1)
        _, first, inverse = np.unique(keys.ravel(), return_index=True, return_inverse=True)
        i = first//count
        prefix = state if t == 1 else state.reshape(-1, 2, 3, 2)[first]
        var = (F@cov@F.T+Q)[0, 0]
        after, cov, x = update(prefix[:, None], cov, data[i], t, sigma**2, 0)
        local = x[:, 0, :, 0]
        logits = local.copy()
        if t < frames-1:
            total += len(i)
            alpha = np.ones(len(i))
            active = np.full(len(i), method != "Local")
            if method in ("Adaptive", "Neural", "Entropy"):
                cheap = features(local, data[i], t, sigma, var)
                if method == "Entropy":
                    active = cheap[:, 0] >= threshold
                else:
                    alpha, _ = gate(cheap, theta)
                    if method == "Adaptive":
                        active = alpha*cheap[:, 0] >= threshold
            chosen += active.sum()
            if np.any(active):
                pred = after[active, 0, :, 0]+after[active, 0, :, 1]
                obs = data[i[active], t+1][:, None, PERMS]
                ll = score(obs, pred[:, :, None], (F@cov@F.T+Q)[0, 0]+sigma**2)
                logits[active] += alpha[active, None]*logsumexp(ll, axis=-1)
        lq = log_softmax(logits, axis=-1)
        cdf = np.exp(lq).cumsum(axis=1)[inverse, :-1]
        draw = (rng.random((n*count, 1)) > cdf).sum(axis=1)
        logw += (local-lq)[inverse, draw].reshape(n, count)
        state = after[inverse, 0, draw].reshape(n, count, 2, 3, 2)
        paths = paths*6+draw.reshape(n, count)
        mass = softmax(logw, axis=1)
        low = np.sum(mass**2, axis=1) > 2/count
        if resample and t < frames-1 and low.any():
            parents = systematic(mass[low], rng)
            sel = (np.where(low)[0][:, None], parents)
            state[low], paths[low] = state[sel], paths[sel]
            logw[low] = 0.
            events += low.sum()
    return paths, mass, float(chosen/max(total, 1)), events/n


def marginals(idx, mass):
    return np.stack([(mass[..., None]*((idx[..., None]//(6**t)) % 6 == np.arange(6))).sum(axis=1)
                     for t in reversed(range(4))], axis=1)


def reference(data, sigma):
    lp, _ = run(data, sigma)
    return marginals(np.broadcast_to(np.arange(1296), lp.shape), np.exp(lp))


def compare(data, sigma, ref, theta, cases, seeds):
    """Interleave configurations to reduce bias from changing CPU load."""
    order = np.random.default_rng(907)
    logs = {case: [] for case in cases}
    for seed in seeds:
        for j in order.permutation(len(cases)):
            method, count, h = case = cases[j]
            start = process_time()
            idx, mass, frac, events = smc(data, sigma, theta, method, count, seed, h)
            estimate = marginals(idx, mass)
            ms = 1000*(process_time()-start)/len(data)
            err = .5*np.abs(estimate-ref).sum(axis=2).mean(axis=1)
            logs[case].append((ms, frac, events, err))
    results = {}
    for case, rows in logs.items():
        times, work, resampling, errors = zip(*rows)
        per_scene = np.mean(errors, axis=0)
        results[case] = (dict(particles=int(case[1]), tv=per_scene.mean(), ms=np.median(times),
                              expanded=np.mean(work), resampling=np.mean(resampling)), per_scene)
    return results


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    sigma = .12
    theta = fit(scenes(111000, 256, sigma), sigma)
    valid = scenes(112000, 96, sigma)
    ref = reference(valid, sigma)
    thresholds = {k: 0. for k in METHODS}
    tuning = {}
    for method in ["Adaptive", "Entropy"]:
        # Smallest error subject to expanding at most half the unique prefixes.
        trials = [.01, .05, .1, .2, .4, .8, 1.2, 3.]
        cases = [(method, 64, h) for h in trials]
        runs = [r[0] for r in compare(valid, sigma, ref, theta, cases, range(3)).values()]
        tuning[method] = list(zip(trials, runs))
        thresholds[method] = min((r["tv"], h) for h, r in tuning[method] if r["expanded"] <= .5)[1]
    results = dict(theta=theta.tolist(), thresholds=thresholds, validation=tuning)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, sd in zip(axes, [.12, .24]):
        data = scenes(113000, 256, sd)
        ref = reference(data, sd)
        pilot = scenes(114000, 96, sd)
        pilot_ref = reference(pilot, sd)
        report = {}
        # Independent timing pilot, fixing adaptive at 64 as the budget reference.
        grid = {m: [(m, c, thresholds[m]) for c in [32, 48, 64, 80, 96, 128, 160]]
                for m in METHODS}
        fixed = {m: grid[m][2] for m in METHODS}
        times = compare(pilot, sd, pilot_ref, theta, sum(grid.values(), []), range(7))
        target = times[fixed["Adaptive"]][0]["ms"]
        selected = {m: min(grid[m], key=lambda case: abs(times[case][0]["ms"]-target))
                    for m in METHODS}
        cases = list(dict.fromkeys([*fixed.values(), *selected.values()]))
        scores = compare(data, sd, ref, theta, cases, range(25, 33))
        boot = np.random.default_rng(420).integers(len(data), size=(2000, len(data)))
        for m in METHODS:
            report[m] = dict(fixed=scores[fixed[m]][0], budget=scores[selected[m]][0],
                             pilot_ms={str(c[1]): times[c][0]["ms"] for c in grid[m]})
            for ref_method in ["Local", "Entropy", "Neural"]:
                diff = scores[fixed[m]][1]-scores[fixed[ref_method]][1]
                ci = np.quantile(diff[boot].mean(1), [.025, .975])
                report[m]["delta_fixed_vs_"+ref_method] = ci.tolist()
        results[str(sd)] = report
        print(sd, report, flush=True)
        pos = np.arange(len(METHODS))
        for key, offset, col in [("fixed", -.19, "#17677c"), ("budget", .19, "#ce6d33")]:
            ax.bar(pos+offset, [r[key]["tv"] for r in report.values()], width=.38,
                   color=col, label="64 particles" if key == "fixed" else "Pilot CPU budget")
        ax.set_xticks(pos, METHODS, rotation=22, ha="right")
        ax.set(title=f"Localization SD {sd}", ylabel="Mean frame TV")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/"smc.png", dpi=150)
    (OUT/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
