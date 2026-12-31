"""Rank previously unsupported endpoints by the observed peaks along a straight corridor."""

from pathlib import Path
import sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from .crossing_pairs import truth
from .splice_fit import save
from .retention_law import OUT


def proposed(r, b):
    off = r["off"]
    f = r["f"]
    x = r["points"]
    a = x[f[:, 3]]
    end = x[off[11] :]
    n, m = len(a), len(end)
    known = np.zeros((n, m), bool)
    ok = b["paths"][:, 7] > 0
    known[b["owner"][ok], b["paths"][ok, 7] - 1 - off[11]] = True
    _, idx = cKDTree(end[:, :2]).query(a[:, :2], k=list(range(1, min(48, m) + 1)))
    i, k = np.where(~known[np.arange(n)[:, None], idx])
    j = idx[i, k]
    left = a[i]
    right = end[j]
    delta = right[:, :2] - left[:, :2]
    distance = np.linalg.norm(delta, axis=1)
    feats = [
        distance,
        k,
        abs(left[:, 2] - right[:, 2]),
        abs(left[:, 3] - right[:, 3]),
        left[:, 2],
        right[:, 2],
    ]
    interior = []
    for t in range(4, 11):
        frac = (t - 3) / 8
        expected = left[:, :2] + delta * frac
        peaks = x[off[t] : off[t + 1]]
        if not len(peaks):
            feats.extend([np.full(len(i), 20.0), np.zeros(len(i)), np.zeros(len(i))])
            interior.append(np.full(len(i), -1))
            continue
        d, v = cKDTree(peaks[:, :2]).query(expected)
        mismatch = np.abs(peaks[v, 3] - ((1 - frac) * left[:, 3] + frac * right[:, 3]))
        feats.extend([d, mismatch, peaks[v, 2]])
        interior.append(np.where(d <= 1.5, v + off[t], -1))
    return dict(
        i=i,
        end=j + off[11],
        x=np.log1p(np.stack(feats, 1)).astype("f"),
        mid=np.stack(interior, axis=1),
        dist=distance,
    )


def model():
    return nn.Sequential(nn.Linear(27, 24), nn.SiLU(), nn.Linear(24, 1))


def restore(d):
    net = model()
    net.load_state_dict({k: torch.tensor(v) for k, v in d["weights"].items()})
    return net.eval()


def select(d, s, budget=4):
    order = np.lexsort((-s, d["i"]))
    ranks = np.arange(len(s))
    first = np.r_[True, np.diff(d["i"][order]) != 0][: len(s)]
    return order[ranks - np.maximum.accumulate(np.where(first, ranks, 0)) < budget]


def score(net, d):
    with torch.no_grad():
        return net(torch.tensor(d["x"])).flatten().numpy()


def fit(cache_k):
    cache, k = cache_k
    torch.set_num_threads(1)
    data = []
    for t in range(0, 489, 12):
        r = dict(np.load(cache / f"{k}_{t}.npz"))
        with np.load(cache / f"p{k}_{t}.npz") as b:
            d = proposed(r, b)
        np.savez(cache / f"c{k}_{t}.npz", **d)
        data.append((d, d["end"] == truth(r)[d["i"], 7]))
    torch.manual_seed(148)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    # Keep all positives and at most 32 negatives per positive per window.
    rng = np.random.default_rng(148)
    xs = []
    ys = []
    for d, y in data[:30]:
        neg = np.flatnonzero(~y)
        sub = np.r_[
            np.flatnonzero(y),
            rng.choice(neg, min(len(neg), 32 * max(int(sum(y)), 1)), replace=False),
        ]
        xs.append(d["x"][sub])
        ys.append(y[sub])
    x = torch.tensor(np.vstack(xs))
    y = torch.tensor(np.concatenate(ys), dtype=torch.float32)
    best = -1
    history = []
    for epoch in range(16):
        for ix in torch.randperm(len(x)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[ix]).flatten(), y[ix]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        gain = int(
            sum(target[select(d, score(net, d))].sum() for d, target in data[31:])
        )
        history.append(gain)
        if gain > best:
            best = gain
            weights = save(net)
    print(k, len(x), int(y.sum()), history, flush=True)
    return dict(
        weights=weights, dev_hits=history, positive=int(y.sum()), training=len(x)
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip([1, 2], pool.map(fit, [(Path(sys.argv[1]), k) for k in [1, 2]])))
    (OUT / "corridor_rank.json").write_text(json.dumps(out) + "\n")
