"""Score the whole path law through its conditional identity marginals."""

import json, sys
from pathlib import Path
import torch
import numpy as np
from .lifetime_phase import data, scenes, acquire, Law, L
from .prefix_lifetime import parse, simulate, stats, TEST, OUT, read


def occupancy(batch):
    # Only for the training conditional. Reserve true peaks of *other* anchors.
    y, g = batch[3], batch[5]
    target = torch.nn.functional.one_hot(y, 13).float()
    counts = torch.zeros(int(g.max()) + 1, L, 13)
    counts.index_add_(0, g, target)
    available = (counts[g] - target) == 0
    available[..., 0] = True
    return available


def risks(net, batch):
    x, d, phase, y, last, g, mag, avail = batch
    v, life, p = net(x, d, phase, mag)
    mask = p * avail[:, None]
    z = mask.sum(-1).clamp_min(1e-12)
    valid = torch.cat([torch.zeros_like(v[..., None]), z.log().cumsum(-1)], -1)
    joint = v[..., None] + life + valid
    lognorm = joint.flatten(1).logsumexp(1)
    posterior = (joint - lognorm[:, None, None]).exp()
    active = posterior[..., 1:].flip(-1).cumsum(-1).flip(-1)
    links = ((active / z)[..., None] * mask[..., 1:]).sum(1)
    mass = links.sum(-1)
    probs = torch.cat([(1 - mass)[..., None], links], -1)
    truth = torch.nn.functional.one_hot(y, 13)
    residual = mass - (y != 0).float()
    # A signed calibration moment at each horizon and five smooth bins.
    membership = (
        -32 * (mass.detach()[..., None] - torch.linspace(0, 1, 5)) ** 2
    ).softmax(-1)
    freq = membership.mean(0)
    cal = ((residual[..., None] * membership).mean(0).square() / (freq + 0.01)).sum(-1)
    brier = (probs - truth).square().sum(-1)
    weights = torch.linspace(1, 3, L)
    score = ((brier.mean(0) + 2 * cal) * weights).sum() / weights.sum()
    loghit = (
        p.gather(-1, y[:, None, :, None].expand(-1, v.shape[1], -1, 1))
        .squeeze(-1)
        .clamp_min(1e-15)
        .log()
    )
    live = torch.arange(L) < last[:, None]
    path = life.gather(-1, last[:, None, None].expand(-1, v.shape[1], 1)).squeeze(
        -1
    ) + (loghit * live[:, None]).sum(-1)
    nll = (lognorm - (v + path).logsumexp(-1)).mean()
    return nll, score


def fit(root, free=False):
    torch.set_num_threads(1)
    start = read("lifetime_weights")
    train = data(scenes(root, 10, 128) + scenes(root, 11, 128))
    train.append(occupancy(train))
    dev = data(scenes(root, 12, 128))
    dev.append(occupancy(dev))
    if free:
        train[-1].fill_(True)
        dev[-1].fill_(True)
    results = {}
    for mode in ["survival", "joint"]:
        for objective in ["likelihood", "calibration"]:
            torch.manual_seed(133)
            net = Law(mode)
            net.load_state_dict(
                {k: torch.tensor(v) for k, v in start[mode]["weights"].items()}
            )
            opt = torch.optim.AdamW(net.parameters(), lr=0.0007)
            key = mode + "_" + objective
            curve = []
            for epoch in range(6):
                for j in torch.randperm(len(train[0])).split(192):
                    nll, score = risks(net, [z[j] for z in train])
                    obj = nll if objective == "likelihood" else score + 0.04 * nll
                    opt.zero_grad()
                    obj.backward()
                    opt.step()
                with torch.no_grad():
                    val = sum(
                        float(risks(net, [z[j] for z in dev])[1]) * len(j)
                        for j in torch.arange(len(dev[0])).split(192)
                    ) / len(dev[0])
                if not curve or val < min(curve):
                    results[key] = dict(
                        epoch=epoch + 1,
                        weights={k: v.tolist() for k, v in net.state_dict().items()},
                    )
                curve.append(val)
                print(key, epoch + 1, val, flush=True)
            results[key]["curve"] = curve
    (OUT / ("free_weights.json" if free else "calibration_weights.json")).write_text(
        json.dumps(results) + "\n"
    )
    return results


def metrics(q, alive, y, last):
    row = stats(q, alive, y, last)
    row["bins"] = []
    for h in [0, 1, 3, 7]:
        mass = np.clip(1 - q[:, h, 0], 0, 1)
        group = np.minimum(9, (10 * mass).astype(int))
        row["bins"].append(
            [
                np.bincount(group, weights=w, minlength=10).tolist()
                for w in [np.ones(len(y)), mass, (y[:, h] > 0).astype(float)]
            ]
        )
    row["ece"] = [
        float(abs(np.subtract(b[1], b[2])).sum() / len(y)) for b in row["bins"]
    ]
    row["gap"] = abs(np.subtract(row["truth"], row["pred"])).tolist()
    return row


def evaluate(root, models, free=False):
    torch.set_num_threads(1)
    result = {}
    for k in TEST:
        batch = data(scenes(root, k, 64))
        row = {}
        for key, spec in models.items():
            net = Law(key.split("_")[0])
            net.load_state_dict(
                {a: torch.tensor(b) for a, b in spec["weights"].items()}
            )
            prior, p, g, y, last = parse(net, batch)
            prob, alive, _, _ = simulate(prior, p, g, 130000 + k)
            row[key] = metrics(prob, alive, y, last)
        result[k] = row
        print(
            k,
            [
                (name, round(z["brier"][-1], 5), round(z["ece"][-1], 5))
                for name, z in row.items()
            ],
            flush=True,
        )
    (OUT / ("free_training.json" if free else "path_calibration.json")).write_text(
        json.dumps(result) + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    free = "--free" in sys.argv
    evaluate(root, fit(root, free), free)
