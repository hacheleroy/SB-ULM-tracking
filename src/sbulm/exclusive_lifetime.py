"""Gibbs bridge for all anchors at a common origin. Integrate out lifetime and velocity."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from .lifetime_phase import L, MODES, Law, data, scenes, acquire, OUT
from .paired_paths import TEST, read, draw


def conditional(prior, p, available):
    # Given paths of all other seeds, survival past a snapshot requires
    # a miss or one of its remaining peaks. The miss is always possible.
    free = p * available[:, None]
    z = free.sum(-1)
    prob = free / np.maximum(z[..., None], 1e-25)
    weights = prior.copy()
    weights[..., 1:] *= np.cumprod(z, axis=-1)
    weights /= weights.sum((1, 2), keepdims=True)
    surv = weights[..., 1:][..., ::-1].cumsum(-1)[..., ::-1]
    endpoint = np.einsum("bvt,bvtk->btk", surv, prob)
    endpoint[..., 0] += 1 - surv.sum(1)
    return weights, prob, endpoint, surv.sum(1)


def simulate(prior, p, group, seed, sweeps=12, burn=4):
    rng = np.random.default_rng(seed)
    n, v, l, k = p.shape
    state = np.zeros((n, l), int)
    available = np.ones((group.max() + 1, l, k), bool)
    rank = np.arange(n) - np.searchsorted(group, group)
    blocks = [np.where(rank == i)[0] for i in range(rank.max() + 1)]
    means = np.zeros_like(p[:, 0], float)
    alive = np.zeros_like(means[..., 0])
    first = None
    frame = np.arange(l)
    for it in range(sweeps):
        for block in rng.permutation(len(blocks)):
            i = blocks[block]
            g = group[i, None]
            available[g, frame, state[i]] = True
            weights, prob, endpoint, surv = conditional(
                prior[i], p[i], available[group[i]]
            )
            rows = np.arange(len(i))
            velocity, last = np.divmod(
                draw(rng.random(len(i)), weights.reshape(len(i), -1)), l + 1
            )
            choice = draw(rng.random((len(i), l)), prob[rows, velocity])
            state[i] = np.where(frame < last[:, None], choice, 0)
            available[g, frame, state[i]] = state[i] == 0
            if it >= burn:
                means[i] += endpoint
                alive[i] += surv
        if it == 0:
            first = state.copy()
    return means / (sweeps - burn), alive / (sweeps - burn), first, state


def stats(prob, alive, y, last):
    # Expected counts under the samples, not F1 of a hard MAP assignment.
    a = np.arange(len(y))
    h = np.array([0, 1, 3, 7])
    truth = y[:, h]
    target = np.eye(13)[truth]
    q = prob[:, h]
    assert np.allclose(q.sum(-1), 1, atol=1e-5)
    correct = (q * target).sum(-1)
    linked = truth > 0
    den = linked.sum(0) + (1 - q[..., 0]).sum(0)
    return dict(
        n=len(y),
        truth=linked.mean(0).tolist(),
        pred=(1 - q[..., 0]).mean(0).tolist(),
        brier=((q - target) ** 2).sum(-1).mean(0).tolist(),
        binary=((q[..., 0] - target[..., 0]) ** 2).mean(0).tolist(),
        f1=(2 * (linked * correct).sum(0) / den).tolist(),
        alive=alive[:, h].mean(0).tolist(),
        reference_alive=(last[:, None] > h).mean(0).tolist(),
        life_brier=((alive[:, h] - (last[:, None] > h)) ** 2).mean(0).tolist(),
    )


@torch.no_grad()
def evaluate(net, batch, seed, mask_phase=False):
    x, d, phase, y, last, group, mag = batch
    if mask_phase:
        x = x.clone()
        x[..., 4:] = 0
    v, life, p = net(x, d, phase, mag)
    if mask_phase:
        # Replace the phase-modulated destination distribution as well.
        hit = 1 - p[..., 0:1]
        p = torch.cat(
            [p[..., 0:1], hit * d / d.sum(-1, keepdim=True).clamp_min(1e-12)], -1
        )
    prior = (v[..., None] + life).exp().numpy()
    p = p.numpy()
    group, y, last = group.numpy(), y.numpy(), last.numpy()
    _, _, single, live = conditional(prior, p, np.ones_like(p[:, 0]))
    result = {"free": stats(single, live, y, last)}
    mean, alive, _, _ = simulate(prior, p, group, seed)
    result["exclusive"] = stats(mean, alive, y, last)
    return result


def run(root):
    torch.set_num_threads(1)
    fit = read("lifetime_weights")
    result = {}
    for k in TEST:
        batch = data(scenes(root, k, 64))
        r = {}
        for name in MODES:
            net = Law(name)
            net.load_state_dict(
                {
                    key: torch.tensor(value)
                    for key, value in fit[name]["weights"].items()
                }
            )
            r[name] = evaluate(net, batch, 130000 + k)
            if name == "joint":
                r["masked"] = evaluate(net, batch, 130000 + k, True)
                r["replica"] = evaluate(net, batch, 230000 + k)
        result[k] = r
        print(
            k,
            [
                (
                    name,
                    *[
                        round(z["exclusive"][key][-1], 5)
                        for key in ["pred", "f1", "brier"]
                    ],
                )
                for name, z in r.items()
            ],
            flush=True,
        )
    (OUT / "exclusive_lifetime.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
