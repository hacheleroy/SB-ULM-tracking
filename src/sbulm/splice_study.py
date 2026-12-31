"""Frequency transfer and randomized, thread-CPU-matched Gibbs comparison."""

from pathlib import Path
from time import thread_time_ns
import json, sys, tempfile
import torch
import numpy as np
from .splice_tune import row, weights
from .splice_fit import restore, load_rows
from .splice_gibbs import build, report, independent, decode
from .retention_law import OUT, read


def physical(b):
    n = len(b["y"])
    r = b["physical"].copy()
    r[:n] = True
    r[b["src"][b["physical"]]] = False
    return r.astype(float)


def empirical(rows):
    # Per anchor, estimate the distribution of stop, physical endpoint,
    # and a different endpoint. Split the latter mass uniformly at test.
    counts = np.ones((2, 3))
    for b in rows:
        n = len(b["y"])
        y = b["y"][:, -1]
        prev = np.full(n, -1)
        sel = b["physical"]
        prev[b["src"][sel]] = b["dest"][sel]
        np.add.at(
            counts,
            ((prev >= 0).astype(int), np.where(y < 0, 0, np.where(y == prev, 1, 2))),
            1,
        )
    counts[0, 1] = 0
    return counts / counts.sum(1, keepdims=True)


def control(b, prior, offset):
    i = b["src"]
    n = len(b["y"])
    old = physical(b)
    prm = prior[(1 - old[:n]).astype(int)]
    extra = (b["dest"] >= 0) & ~b["physical"]
    count = np.bincount(i[extra], minlength=n)
    p = np.where(extra, prm[i, 2] / np.maximum(count[i], 1), prm[i, 1])
    p[:n] = prm[:, 0]
    return p[b["group"]] * np.exp(offset)


def valid_sample(b, idx):
    assert ((idx >= b["ptr"][:-1]) & (idx < b["ptr"][1:])).all()
    links = b["paths"][idx]
    z = links[links > 0]
    assert len(np.unique(z)) == len(z)
    return links


def calibrated_cut(rows, theta):
    cuts = np.arange(0.10, 0.51, 0.025)
    hit = np.zeros(len(cuts))
    pred = np.zeros_like(hit)
    total = 0
    for t, (b, sampler, d, offset) in enumerate(rows):
        q, *_ = sampler.sample(weights(d, theta, offset), 1450000 + t, -16)
        y = b["y"][:, -1]
        total += (y >= 0).sum()
        for j, c in enumerate(cuts):
            z = decode(b, q, c)
            pred[j] += (z >= 0).sum()
            hit[j] += ((z == y) & (y >= 0)).sum()
    return float(cuts[np.argmax(2 * hit / (pred + total))])


def record(b, q, cut):
    m = report(b, q)
    y = b["y"][:, -1]
    old = np.full(len(y), -1)
    p = b["physical"]
    old[b["src"][p]] = b["dest"][p]
    new = decode(b, q, cut)
    ok = (new == y) & (y >= 0)
    m["selected"] = dict(
        correct=int(ok.sum()),
        links=int((new >= 0).sum()),
        gain=int((ok & (new != old)).sum()),
        lost=int(((y >= 0) & (old == y) & ~ok).sum()),
    )
    # Calibration of the event that a matched positive link exists.
    mass = 1 - q[: len(y)]
    m["exist"] = float(np.mean((mass - (y >= 0)) ** 2))
    return m


def average(items):
    return {
        k: (
            average([r[k] for r in items])
            if isinstance(v, dict)
            else float(np.mean([r[k] for r in items]))
        )
        for k, v in items[0].items()
    }


def study(cache, source, fn):
    net = restore(read("splice_fit")[str(source)]["weights"])
    theta = read("splice_tune")[str(source)]["theta"]
    original = [1, 0, 0, 0]
    src = load_rows(cache, source)
    prior = empirical(src[:30])
    cut = calibrated_cut([row(fn, net, b) for b in src[31:]], theta)
    del src
    rng = np.random.default_rng(145)
    out = []
    for t, b in enumerate(load_rows(cache, 3 - source)):
        tic = thread_time_ns()
        _, sampler, d, offset = row(fn, net, b)
        w = weights(d, theta, offset)
        setup = (thread_time_ns() - tic) * 1e-6
        laws = {
            "empirical": control(b, prior, offset),
            "bridge": weights(d, original, offset),
        }
        if theta != original:
            laws["tuned"] = w
        record0 = dict(
            start=12 * t,
            n=len(b["y"]),
            true=int((b["y"][:, -1] >= 0).sum()),
            setup=setup,
            physical=record(b, physical(b), cut),
            free=record(b, independent(b, w), cut),
            runs={},
        )
        for budget in (2, 8, -16):
            results = {k: [] for k in laws}
            draws = {k: [] for k in laws}
            for j in range(4):
                for method in rng.permutation(list(laws)):
                    q, idx, steps, ms = sampler.sample(
                        laws[method],
                        14500000 + t * 100 + j,
                        budget * 1000000 if budget > 0 else budget,
                    )
                    draws[method].append(valid_sample(b, idx))
                    assert np.allclose(np.bincount(b["src"], weights=q), 1)
                    results[method].append(
                        dict(**record(b, q, cut), steps=steps, ms=ms)
                    )
            run = {}
            for name, items in results.items():
                x = np.stack(draws[name])
                i, j = np.triu_indices(4, 1)
                diff = x[i] != x[j]
                run[name] = dict(
                    **average(items),
                    different=float(diff.any(-1).mean()),
                    endpoint_different=float(diff[:, :, -1].mean()),
                )
            if theta == original:
                run["tuned"] = run["bridge"]
            record0["runs"][budget] = run
        out.append(record0)
        if t % 10 == 0:
            print(source, t, flush=True)
    return dict(
        source=source, target=3 - source, cut=cut, prior=prior.tolist(), rows=out
    )


def main(cache):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        fn = build(tmp)
        for source in (1, 2):
            d = study(cache, source, fn)
            (OUT / f"splice_from_{source}.json").write_text(
                json.dumps(d, separators=(",", ":")) + "\n"
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
