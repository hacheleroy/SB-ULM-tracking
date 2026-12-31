"""Posterior evaluation and feasible decisions over the complete prediction horizon."""

import sys, tempfile, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .crossing_pairs import compare
from .path_kernel import classes, restore
from .splice_gibbs import build, Bridge
from .splice_study import valid_sample
from .retention_law import read, OUT


def infer(b, net, fn, seed):
    with torch.no_grad():
        w = net(torch.tensor(b["x"])).flatten().clamp(-20, 20).exp().numpy()
    sampler = Bridge(fn, dict(b, src=b["owner"]))
    q = np.mean([sampler.sample(w, seed + rep, -32)[0] for rep in range(4)], axis=0)
    assert np.allclose(np.add.reduceat(q, b["ptr"][:-1]), 1)
    g = classes(b)
    m = np.bincount(g.flatten(), weights=q.repeat(8))
    return q, m[g], m @ m


def decide(b, probs, cut):
    """Greedy feasible expected utility, retaining a private all-null option."""
    paths = b["paths"]
    gain = ((probs - cut) * (paths > 0)).sum(1)
    return greedy(b, gain)


def greedy(b, gain, limit=None):
    paths = b["paths"]
    order = np.argsort(-gain, kind="stable")
    choice = b["ptr"][:-1].copy()
    locked = set()
    used = set()
    for j in order:
        if gain[j] <= 0 or len(locked) == limit:
            break
        i = b["owner"][j]
        if i in locked:
            continue
        keys = set(paths[j])
        keys.discard(0)
        if keys.isdisjoint(used):
            choice[i] = j
            used.update(keys)
            locked.add(i)
    return valid_sample(b, choice) - 1


def matched(b, q, a):
    count = int((a >= 0).any(1).sum())
    z = greedy(b, q * (b["paths"] > 0).any(1), count)
    assert (z >= 0).any(1).sum() == count
    return diagnostics(z, b["y"], a)


def diagnostics(z, y, a):
    active = (y >= 0).any(1)
    return dict(
        **compare(z, y, a),
        active=int(active.sum()),
        proposed=int((z >= 0).any(1).sum()),
        long_exact=int(((z == y).all(1) & ((y >= 0).sum(1) >= 4)).sum()),
        long_n=int(((y >= 0).sum(1) >= 4).sum()),
        exact=int(((z == y).all(1) & active).sum()),
        perfect=int((z == y).all(1).sum()),
        n=len(y),
    )


def evaluate(b, post, cut, a):
    q, p, sq = post
    y = b["y"]
    z = decide(b, p, cut)
    n = len(y)
    hit = b["paths"] == y[b["owner"]] + 1
    return dict(
        **diagnostics(z, y, a),
        frame=1 + (sq - 2 * q @ hit.sum(1)) / (8 * n),
        path=1 + (q @ q - 2 * q @ hit.all(1)) / n,
    )


def calibrate(cache, net, fn, k):
    cuts = np.arange(0.1, 0.56, 0.05)
    total = np.zeros((len(cuts), 3))
    for j in range(31, 41):
        b = dict(np.load(cache / f"p{k}_{12*j}.npz"))
        _, p, _ = infer(b, net, fn, 1470000 + j * 10)
        y = b["y"]
        for t, c in enumerate(cuts):
            z = decide(b, p, c)
            total[t] += [((y == z) & (y >= 0)).sum(), (y >= 0).sum(), (z >= 0).sum()]
    return float(cuts[np.argmax(2 * total[:, 0] / total[:, 1:].sum(1))])


def path_cut(cache, net, fn, k):
    # Exact nonempty trajectory F1 on the validation windows only.
    cuts = np.arange(0, 0.501, 0.025)
    total = np.zeros((len(cuts), 3))
    for j in range(31, 41):
        b = dict(np.load(cache / f"p{k}_{12*j}.npz"))
        q, _, _ = infer(b, net, fn, 1470000 + j * 10)
        pos = (b["paths"] > 0).any(1)
        y = b["y"]
        active = (y >= 0).any(1)
        for l, c in enumerate(cuts):
            z = greedy(b, (q - c) * pos)
            total[l] += [
                ((y == z).all(1) & active).sum(),
                active.sum(),
                (z >= 0).any(1).sum(),
            ]
    return float(cuts[np.argmax(2 * total[:, 0] / total[:, 1:].sum(1))])


def run(arg):
    cache, k = arg
    torch.set_num_threads(1)
    source = 3 - k
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        nets = {key: restore(d) for key, d in read("path_kernel")[str(source)].items()}
        cuts = {key: calibrate(cache, net, fn, source) for key, net in nets.items()}
        cuts["exact_decision"] = path_cut(cache, nets["whole"], fn, source)
        rows = []
        for j in range(41):
            b = dict(np.load(cache / f"p{k}_{12*j}.npz"))
            with np.load(cache / f"{k}_{12*j}.npz") as r:
                a = r["f"][:, 4:]
            y = b["y"]
            z = dict(
                start=12 * j,
                physical=dict(
                    **diagnostics(a, y, a),
                    frame=2.0 * np.mean(a != y),
                    path=2.0 * np.mean((a != y).any(1)),
                ),
            )
            for key, net in nets.items():
                post = infer(b, net, fn, 1475000 + j * 10)
                z[key] = evaluate(b, post, cuts[key], a)
                if key in ("whole", "frames"):
                    z[key + "_matched"] = matched(b, post[0], a)
                if key == "whole":
                    q = post[0]
                    z["exact_decision"] = diagnostics(
                        greedy(
                            b, (q - cuts["exact_decision"]) * (b["paths"] > 0).any(1)
                        ),
                        y,
                        a,
                    )
                    null = q[b["ptr"][:-1]][b["owner"]]
                    z["mode"] = diagnostics(greedy(b, q - null), y, a)
                    z["positive"] = diagnostics(
                        greedy(b, q * (b["paths"] > 0).any(1)), y, a
                    )
                z[key + "_fixed"] = diagnostics(decide(b, post[1], 0.3), y, a)
            rows.append(z)
        return dict(cuts=cuts, rows=rows)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip([1, 2], pool.map(run, [(Path(sys.argv[1]), k) for k in [1, 2]])))
    (OUT / "path_decisions.json").write_text(json.dumps(out) + "\n")
