"""Leave one ULTRA-SR frequency out. Stage one uses per-anchor proper scores."""

from pathlib import Path
import sys, json
import torch
from torch import nn
import numpy as np
from .splice_bank import supervise
from .retention_law import OUT


def net():
    return nn.Sequential(nn.Linear(23, 24), nn.SiLU(), nn.Linear(24, 1))


def pack(row):
    mid, end = supervise(row, row["y"])
    src = row["src"].astype("int64")
    g = row["group"].astype("int64")
    offset = -np.log(np.bincount(g)[g]).astype("f")
    return dict(
        x=torch.from_numpy(row["x"]),
        offset=torch.from_numpy(offset),
        owner=torch.from_numpy(src[g]),
        g=torch.from_numpy(g),
        src=torch.from_numpy(src),
        mid=torch.tensor(mid, dtype=torch.float32),
        end=torch.tensor(end, dtype=torch.float32),
        n=len(row["y"]),
    )


def score(model, b):
    return model(b["x"]).flatten() + b["offset"]


def loss(model, b):
    s = score(model, b).clamp(-25, 25)
    n = b["n"]
    w = s.exp()
    norm = w.new_zeros(n).index_add_(0, b["owner"], w)
    prob = w / norm[b["owner"]]
    q = w.new_zeros(len(b["src"])).index_add_(0, b["g"], prob)
    p = w.new_zeros(n).index_add_(0, b["src"], q * b["end"])
    h = w.new_zeros(n, 7).index_add_(0, b["owner"], prob[:, None] * b["mid"])
    # A missing class has constant log loss. The endpoint Brier score
    # remains informative even when all represented classes are wrong.
    return (
        -torch.log(p + 1e-6).mean()
        - 0.3 * torch.log(h + 1e-6).mean()
        + (q.square().sum() - 2 * p.sum() + n) / n
    )


def load_rows(cache, k):
    return [dict(np.load(cache / f"b{k}_{t}.npz")) for t in range(0, 489, 12)]


def save(model):
    return {k: v.tolist() for k, v in model.state_dict().items()}


def restore(d):
    model = net()
    model.load_state_dict({k: torch.tensor(v) for k, v in d.items()})
    return model.eval()


def fit(rows):
    torch.manual_seed(144)
    model = net()
    train, dev = rows[:30], rows[31:]
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    best = float("inf")
    history = []
    for epoch in range(18):
        for ix in torch.randperm(len(train)):
            obj = loss(model, train[ix])
            opt.zero_grad()
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        with torch.no_grad():
            val = np.mean([loss(model, b).item() for b in dev])
            if val < best:
                weights = save(model)
                best = val
            history.append(val)
        print(epoch, val, flush=True)
    return dict(weights=weights, history=history, epoch=int(np.argmin(history)) + 1)


def main(cache):
    torch.set_num_threads(1)
    out = {}
    for k in (1, 2):
        out[k] = fit([pack(row) for row in load_rows(cache, k)])
    (OUT / "splice_fit.json").write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
