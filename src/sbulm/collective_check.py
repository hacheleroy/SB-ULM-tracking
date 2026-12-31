"""Test a learned pool proposal with an exact auxiliary-variable correction."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from .paired_paths import decoder, singles, scenes, acquire, OUT, TEST
from .collective_law import features, partition, marginals, exact_scores, choose, chain

SIZES = [3, 5, 8]
K = 12
STEPS = 128


def groups(root, ids, limit):
    net = decoder()
    for k in ids:
        counts = {n: 0 for n in SIZES}
        for i, (t, xy, iq, *_) in enumerate(scenes(root, k, 64)):
            if min(counts.values()) >= limit:
                break
            f = np.bincount(t, minlength=4)[:4].argmax()
            piv = np.flatnonzero(t == f)
            if all(counts[n] >= limit or len(piv) < n for n in SIZES):
                continue
            w, p, _ = singles(net, (t, xy, iq))
            p = p[:, :, f + 1 : f + 9]
            for n in SIZES:
                if len(piv) < n or counts[n] >= limit:
                    continue
                ix = piv[:n]
                counts[n] += 1
                yield k, i, w[ix] / w[ix].sum(1, keepdims=True), p[ix]


def take(p, v):
    return p[np.arange(len(p)), v].transpose(0, 2, 1, 3)


def propose(w, count, rng):
    return np.stack([rng.choice(len(row), count, p=row) for row in w], 1)


def fit(root, rng):
    rows = []
    for k, i, w, p in groups(root, [10, 11], 8):
        a = take(p, propose(w, 16, rng)).reshape(-1, len(w), 13)
        rows.append((features(a), np.log(partition(a))))
    x, y = map(np.concatenate, zip(*rows))
    return np.linalg.solve(x.T @ x + 1e-4 * np.eye(x.shape[1]), x.T @ y)


def reduced(w, p):
    # Keep the most probable velocity and a spatially different rival.
    a = w.argmax(1)
    i = np.arange(len(w))
    delta = ((p - p[i, a][:, None]) ** 2).sum((2, 3))
    b = (w * delta).argmax(1)
    b = np.where(b == a, (a + 1) % w.shape[1], b)
    j = np.stack([a, b], 1)
    # Equiprobable alternatives create a reproducible ambiguity stress test.
    return np.full(j.shape, 0.5), p[i[:, None], j]


def reference(w, p):
    n = len(p)
    v = np.indices((2,) * n).reshape(n, -1).T
    z = take(p, v)
    r = softmax(exact_scores(z) + np.log(w[np.arange(n), v]).sum(1))
    return np.einsum("b,bik->ik", r, marginals(z[:, -1]))


def trial(w, p, coef, rng, ref):
    n = len(w)
    seed = rng.integers(2**32)
    results = {}
    for name in ("plain", "pair", "learned"):
        rng2 = np.random.default_rng(seed)
        start = time.process_time()
        m = 1 if name == "plain" else K
        v = propose(w, m * STEPS, rng2).reshape(STEPS, m, n)
        u = rng2.random(STEPS)
        j, corr = np.zeros(STEPS, int), 0.0
        if name == "pair":
            # Precompute each velocity pair once and reuse across the pool.
            f = np.zeros((STEPS, K, 1))
            for a, b in zip(*np.triu_indices(n, 1)):
                dots = p[a, :, :, 1:].transpose(1, 0, 2) @ p[b, :, :, 1:].transpose(
                    1, 2, 0
                )
                table = np.log1p(-np.clip(dots, 0, 1 - 1e-14)).sum(0)
                f[..., 0] += table[v[..., a], v[..., b]]
            j, corr = choose(np.ones(1), f, rng2)
        if name == "learned":
            f = (
                features(take(p, v.reshape(-1, n)).reshape(-1, n, 13))
                .reshape(STEPS, K, 8, -1)
                .sum(2)
            )
            j, corr = choose(coef, f, rng2)
        chosen = take(p, v[np.arange(STEPS), j])
        logz = exact_scores(chosen)
        idx = chain(logz + corr, u)
        mu = marginals(chosen[:, -1])
        seconds = time.process_time() - start
        row = dict(
            acceptance=float(np.mean(np.diff(idx) > 0)),
            ms=1000 * seconds,
            distinct=int(len(np.unique(v[np.arange(STEPS), j][idx], axis=0))),
        )
        if ref is not None:
            row["error"] = [
                float(np.sum((mu[idx[8:m]].mean(0) - ref) ** 2) / n)
                for m in (24, 56, 128)
            ]
        results[name] = row
    return results


def run(root):
    torch.set_num_threads(1)
    rng = np.random.default_rng(132)
    coef = fit(root, rng)
    rows = []
    print(coef, flush=True)
    for k, i, w, p in groups(root, TEST, 4):
        r, s = reduced(w, p)
        ref = reference(r, s)
        rows.append(
            dict(
                movie=k,
                scene=i,
                seeds=len(w),
                binary=trial(r, s, coef, rng, ref),
                full=trial(w, p, coef, rng, None),
            )
        )
        if len(rows) % 9 == 0:
            print(len(rows), flush=True)
    (OUT / "collective_check.json").write_text(
        json.dumps(dict(pool=K, steps=STEPS, coef=coef.tolist(), rows=rows)) + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    run(root)
