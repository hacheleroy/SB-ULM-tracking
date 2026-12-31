"""Equal endpoint slots, frozen path model and decision threshold across proposal methods."""

from pathlib import Path
import json, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from . import corridor_rank as rank
from . import path_kernel as kernel
from .crossing_pairs import truth
from .path_decisions import infer, evaluate, matched
from .splice_gibbs import build
from .retention_law import read, OUT


def augment(r, d, ix):
    i = d["i"][ix]
    e = d["end"][ix]
    return np.vstack(
        [
            np.c_[i, p, e]
            for p in [np.full((len(ix), 7), -1), r["f"][i, 4:11], d["mid"][ix]]
        ]
    )


def covered(b, y):
    z = (b["paths"][:, -1] - 1 == y[b["owner"], -1]) & (y[b["owner"], -1] >= 0)
    return int(len(np.unique(b["owner"][z])))


def run(args):
    cache, k = args
    torch.set_num_threads(1)
    source = str(3 - k)
    ranker = rank.restore(read("corridor_rank")[source])
    net = kernel.restore(read("path_kernel")[source]["whole"])
    base = read("path_decisions")[str(k)]
    cut = base["cuts"]["whole"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        for j in range(41):
            t = j * 12
            r = dict(np.load(cache / f"{k}_{t}.npz"))
            d = dict(np.load(cache / f"c{k}_{t}.npz"))
            y = truth(r)
            with np.load(cache / f"p{k}_{t}.npz") as original:
                c = covered(original, y)
            possible = d["end"] == y[d["i"], -1]
            stats = dict(
                start=t,
                base=c,
                available=int(possible.sum()),
                true=int((y[:, -1] >= 0).sum()),
            )
            for key, s in [("nearest", -d["dist"]), ("ranked", rank.score(ranker, d))]:
                ix = rank.select(d, s)
                b = kernel.build(r, augment(r, d, ix))
                b["y"] = y
                post = infer(b, net, fn, 1475000 + j * 10)
                assert covered(b, y) == c + possible[ix].sum()
                stats[key + "_matched"] = matched(b, post[0], r["f"][:, 4:])
                stats[key] = dict(
                    slots=len(ix),
                    added=int(possible[ix].sum()),
                    **evaluate(b, post, cut, r["f"][:, 4:]),
                )
            assert stats["nearest"]["slots"] == stats["ranked"]["slots"]
            rows.append(stats)
            if j % 10 == 0:
                print(k, t, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip([1, 2], pool.map(run, [(Path(sys.argv[1]), k) for k in [1, 2]])))
    (OUT / "corridor_test.json").write_text(json.dumps(out) + "\n")
