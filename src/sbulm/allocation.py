"""Allocate a fixed number of next-frame likelihood evaluations across crossings."""
from itertools import permutations
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp, softmax, xlogy
import torch
from torch import nn

OUT = Path('results/allocation')
SEEDS = [103, 104, 105, 106, 107]
GROUP, TEST, TRAIN = 32, 1024, 4096
BUDGET = [0, 4, 8, 16, 24, 32]
CASES = {'Three': (3, 'clean'), 'Four': (4, 'clean'),
         'One miss': (3, 'miss'), 'Miss + clutter': (3, 'clutter')}


def simulate(count, n, event, seed):
    rng = np.random.default_rng(seed)
    mean = rng.normal(size=(count, n, 2)) * rng.uniform(.03, .55, (count, 1, 1))
    velocity = rng.normal(0, .35, mean.shape)
    sd = rng.uniform(.09, .26, (count, 1, 1))
    persistence = rng.uniform(.05, .95, (count, 1, 1))
    z = rng.normal(size=mean.shape)
    now = mean+sd*z
    future = mean+velocity+sd*(persistence*z+rng.normal(size=mean.shape))
    if event != 'clean':
        keep = rng.permuted(np.broadcast_to(np.arange(n), (count, n)), axis=1)[:, 1:]
        now = now[np.arange(count)[:, None], keep]
        if event == 'clutter':
            now = np.concatenate([now, rng.normal(0, .6, (count, 1, 2))], 1)
    def shuffle(a):
        return a[np.arange(count)[:, None], rng.random(a.shape[:2]).argsort(1)]
    return mean, velocity, sd, persistence, shuffle(now), shuffle(future)


def assignments(n, event):
    if event == 'clean':
        return np.array(list(permutations(range(n))))
    m = n if event == 'clutter' else n-1
    return np.array([p[:i]+(-1,)+p[i:] for p in permutations(range(m), n-1) for i in range(n)])


def local(batch, event):
    mean, velocity, sd, rho, obs, _ = batch
    n = mean.shape[1]
    ids = assignments(n, event)
    present = (ids >= 0)[None, :, :, None]
    error = (obs[:, ids]-mean[:, None])*present
    logp = -.5*((error/sd[:, None])**2).sum((2, 3))
    if event == 'clutter':
        unused = n*(n-1)//2-np.maximum(ids, 0).sum(1)
        logp -= .5*((obs[:, unused]/.6)**2).sum(2)
    q = softmax(logp, axis=1)
    # Integrate out the unobserved innovation of a missed track.
    pred = (mean+velocity)[:, None]+rho[:, None]*error
    var = sd[:, None]**2*(1+rho[:, None]**2*(~present))
    return q, pred, var


def expand(q, pred, var, future):
    order = np.array(list(permutations(range(future.shape[1]))))
    delta = future[:, None, order]-pred[:, :, None]
    ll = -.5*(delta**2/var[:, :, None]).sum((3, 4))
    return softmax(np.log(np.maximum(q, 1e-300))+logsumexp(ll, axis=2), axis=1)


def features(batch, q, pred):
    _, _, sd, rho, _, _ = batch
    gap = np.sort(q, axis=1)
    entropy = -xlogy(q, q).sum(1)
    center = (q[:, :, None, None]*pred).sum(1, keepdims=True)
    spread = (q[:, :, None, None]*((pred-center)/sd[:, None])**2).sum((1, 2, 3))
    return np.column_stack([entropy, gap[:, -1]-gap[:, -2], (q*q).sum(1),
                            rho.ravel(), np.sqrt(spread), sd.ravel()])


def teacher(batch, event):
    q, pred, var = local(batch, event)
    p = np.vstack([expand(q[i], pred[i], var[i], batch[-1][i])
                   for i in np.array_split(np.arange(len(q)), max(1, len(q)//64))])
    return q, p, features(batch, q, pred), .5*abs(q-p).sum(1)


def fit(x, target, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(),
                          nn.Linear(16, 1), nn.Softplus())
    opt = torch.optim.Adam(model.parameters(), lr=.008)
    generator = torch.Generator().manual_seed(410)
    for _ in range(250):
        i = torch.randint(len(x), (128,), generator=generator)
        loss = (model(x[i]).flatten()-target[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def select(scores, k):
    if not 0 <= k <= GROUP or len(scores) % GROUP:
        raise ValueError('Require full groups and a valid budget')
    rank = (-scores.reshape(-1, GROUP)).argsort(1).argsort(1)
    return (rank < k).ravel()


@torch.no_grad()
def propose(batch, event, policy, model, k, rng):
    q, pred, var = local(batch, event)
    if policy == 'Random':
        rank = rng.random(len(q))
    elif policy == 'Entropy':
        rank = -xlogy(q, q).sum(1)
    else:
        rank = model(torch.Tensor(features(batch, q, pred))).numpy().ravel()
    take = select(rank, k)
    if take.any():
        q[take] = expand(q[take], pred[take], var[take], batch[-1][take])
    return q, take


def particle_error(q, p, u):
    # Replay of a two-step importance sampler. The second assignment is integrated
    # out, so the normalized correction for a sampled first assignment uses p/q.
    ids = (u[:, :, None] > q.cumsum(1)[:, None, :-1]).sum(2)
    counts = np.zeros_like(q)
    np.add.at(counts, (np.arange(len(q))[:, None], ids), 1)
    w = counts*p/np.maximum(q, 1e-300)
    w /= w.sum(1, keepdims=True)
    return .5*abs(w-p).sum(1)


def interval(delta):
    per_group = delta.reshape(-1, GROUP).mean(1)
    ids = np.random.default_rng(42).integers(len(per_group), size=(2000, len(per_group)))
    return np.quantile(per_group[ids].mean(1), [.025, .975]).tolist()


def evaluate(batch, event, models):
    local_q, target, _, gain = teacher(batch, event)
    result = {}
    for k in BUDGET:
        curves, base = {}, None
        for method in ['Entropy', 'Random', 'Learned', 'Oracle']:
            errors, times, particles = [], [], []
            for seed, model in zip(SEEDS, models):
                rng = np.random.default_rng(seed)
                if method == 'Oracle':
                    take = select(gain, k)
                    q = np.where(take[:, None], target, local_q)
                else:
                    start = perf_counter()
                    q, take = propose(batch, event, method, model, k, rng)
                    times.append((perf_counter()-start)*1e6/len(q))
                errors.append(.5*abs(q-target).sum(1))
                u = np.random.default_rng(900+seed).random((len(q), 64))
                particles.append(particle_error(q, target, u).mean())
            tv = np.mean(errors, 0)
            if base is None:
                base = tv
            curves[method] = dict(tv=tv.mean(), seed_tv=np.mean(errors, 1).tolist(),
                                  delta_entropy_ci=interval(tv-base), replay64=np.mean(particles),
                                  us=np.median(times) if times else None)
        result[str(k)] = curves
    return result


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    _, _, x, gain = teacher(simulate(TRAIN, 3, 'clean', 6400), 'clean')
    models = [fit(torch.Tensor(x), torch.Tensor(gain), seed) for seed in SEEDS]
    results = {}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.45), layout='constrained')
    for i, (name, (n, event)) in enumerate(CASES.items()):
        r = evaluate(simulate(TEST, n, event, 6500+i), event, models)
        results[name] = r
        print(name, r['8'], flush=True)
        for method, color in zip(r['8'], ['#b8682a', '#888888', '#006f8a', '#55336e']):
            axes[i].plot(BUDGET, [r[str(k)][method]['tv'] for k in BUDGET],
                         'o-', color=color, markersize=3, label=method)
        axes[i].set(title=name, xlabel='Expansions per 32', xticks=[0, 8, 16, 24, 32])
        axes[i].grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Mean proposal TV')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, fontsize=9)
    fig.savefig(OUT/'budget.png', dpi=140)
    (OUT/'metrics.json').write_text(json.dumps(dict(results=results, seeds=SEEDS, test=TEST,
        train=TRAIN, group=GROUP, torch=str(torch.__version__),
        peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
