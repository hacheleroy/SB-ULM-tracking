"""A proper trajectory score on unique continuations including all miss patterns in the bank."""

from pathlib import Path
import sys, json
import torch
import numpy as np
from torch import nn
from concurrent.futures import ProcessPoolExecutor
from .crossing_pairs import candidates, truth
from .splice_bank import descriptors
from .splice_fit import save
from .retention_law import OUT


def variants(r, extra=None):
    f = r["f"][:, 4:]
    n = len(f)
    i, j = r["i"], r["j"]
    a = np.arange(8)
    # Eight prefix lengths plus the complete physical track.
    rows = [
        np.c_[
            np.repeat(np.arange(n), 9),
            np.where(a < np.arange(9)[:, None], f[:, None, :], -1).reshape(-1, 8),
        ]
    ]
    for t in range(8):
        rows.append(np.c_[i, np.where(a < t, f[i], r["b"][j, 4:])])
    rows.append(np.c_[i, np.full((len(i), 7), -1), r["b"][j, -1]])
    u, v, t = candidates(r)[0].T
    for s, d in [(u, v), (v, u)]:
        rows.append(np.c_[s, np.where(a < t[:, None], f[s], f[d])])
    if extra is not None:
        rows.append(extra)
    return np.unique(np.vstack(rows), axis=0)


def build(r, extra=None):
    z = variants(r, extra)
    i, p = z[:, 0], z[:, 1:]
    n = len(r["f"])
    ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=n))]
    assert np.all(p[ptr[:-1]] == -1)
    same = (p[:, -1] == r["f"][i, 11]) & (p[:, -1] >= 0)
    features = descriptors(r, i, p, same)
    # Encode the miss pattern and local consistency along each trajectory.
    full = np.c_[r["f"][i, 3], p]
    x = r["points"][full]
    ok = full >= 0
    adjacent = ok[:, 1:] & ok[:, :-1]
    step = np.log1p(np.linalg.norm(np.diff(x[:, :, :2], axis=1), axis=2)) * adjacent
    da = np.abs(np.diff(x[:, :, 3], axis=1)) * adjacent
    features = np.c_[features, ok[:, 1:], step, da].astype("f")
    return dict(
        x=features,
        owner=i,
        ptr=ptr.astype("i"),
        paths=(p + 1).astype("i"),
        group=np.arange(len(i), dtype="i"),
    )


def classes(b):
    """Unique class per anchor, frame and destination, including null."""
    p = b["paths"].astype(np.int64)
    code = (8 * b["owner"][:, None] + np.arange(8)) * (int(p.max()) + 1) + p
    return np.unique(code.ravel(), return_inverse=True)[1].reshape(p.shape)


def pack(b):
    h = classes(b)
    y = b["y"] + 1
    match = y[b["owner"]] == b["paths"]
    return dict(
        x=torch.tensor(b["x"]),
        owner=torch.tensor(b["owner"]),
        n=len(y),
        group=torch.tensor(h),
        m=int(h.max() + 1),
        hit=torch.tensor(match, dtype=torch.float32),
        exact=torch.tensor(match.all(1), dtype=torch.float32),
    )


def model():
    return nn.Sequential(nn.Linear(47, 32), nn.SiLU(), nn.Linear(32, 1))


def restore(config):
    net = model()
    net.load_state_dict({k: torch.tensor(v) for k, v in config["weights"].items()})
    return net.eval()


def cost(net, b, whole):
    w = net(b["x"]).flatten().clamp(-20, 20).exp()
    i, n = b["owner"], b["n"]
    q = w / w.new_zeros(n).index_add_(0, i, w)[i]
    g = b["group"] if whole != "terminal" else b["group"][:, 7:]
    hit = b["hit"] if whole != "terminal" else b["hit"][:, 7:]
    marg = w.new_zeros(b["m"]).index_add_(
        0, g.flatten(), q[:, None].expand_as(g).reshape(-1)
    )
    score = 1 + (marg.square().sum() - 2 * (q[:, None] * hit).sum()) / (n * g.shape[1])
    if whole == "whole":
        exact = 1 + (q.square().sum() - 2 * q.dot(b["exact"])) / n
        score = 0.75 * score + 0.25 * exact
    return score


def fit(data, whole):
    torch.manual_seed(147)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    best = np.inf
    history = []
    for epoch in range(20):
        for ix in torch.randperm(30):
            loss = cost(net, data[ix], whole)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        with torch.no_grad():
            dev = float(np.mean([cost(net, b, whole).item() for b in data[31:]]))
        history.append(dev)
        if dev < best:
            best = dev
            weights = save(net)
    return dict(weights=weights, history=history, epoch=int(np.argmin(history)) + 1)


def run(args):
    cache, k = args
    torch.set_num_threads(1)
    data = []
    for t in range(0, 489, 12):
        r = dict(np.load(cache / f"{k}_{t}.npz"))
        b = build(r)
        b["y"] = truth(r)
        np.savez(cache / f"p{k}_{t}.npz", **b)
        data.append(pack(b))
    print(k, "prepared", flush=True)
    return {key: fit(data, key) for key in ["whole", "terminal", "frames"]}


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        fits = dict(
            zip([1, 2], pool.map(run, [(Path(sys.argv[1]), k) for k in [1, 2]]))
        )
    (OUT / "path_kernel.json").write_text(json.dumps(fits) + "\n")
