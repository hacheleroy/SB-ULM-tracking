"""Control for restricting each seed to a finite path bank.

Gibbs updates one seed's velocity and all eight associations jointly, conditional
on all other paths. Integrate out the velocity and endpoint class for scoring.
"""

import json, sys
from pathlib import Path
import numpy as np
from .crowded_paths import L, TEST, OUT, acquire, samples, local


def prepare(law):
    w, hit, dist = law
    ids = []
    prob = []
    for h, d in enumerate(dist):
        j, a, _ = local(d, hit[:, :, h], h)
        pad = ((0, 0), (0, 0), (0, 3 - a.shape[-1]))
        ids.append(np.pad(j, pad))
        prob.append(np.pad(a, pad))
    return w, np.stack(ids, 2), np.stack(prob, 2)


def update(w, p, valid):
    # Velocity law times remaining mass in every snapshot.
    free = p * valid
    miss = np.maximum(1 - p.sum(-1), 0)
    mass = free.sum(-1) + miss
    weight = w * mass.prod(-1)
    weight /= weight.sum(-1, keepdims=True)
    return weight, free / np.maximum(mass[..., None], 1e-30)


def simulate(model, rng, sweeps=64, burn=16):
    w, ids, p = model
    n, v, t, _ = p.shape
    k = int(ids.max()) + 1
    free = np.ones((t, k), bool)
    dest = np.zeros((n, t), int)
    terminal = np.zeros((n, k))
    frame = np.arange(t)
    h = frame[None, :, None]
    for step in range(sweeps):
        for i in rng.permutation(n):
            free[frame, dest[i]] = True
            weight, row = update(w[i], p[i], free[h, ids[i]])
            a = min(int(np.searchsorted(weight.cumsum(), rng.random())), v - 1)
            pick = (rng.random((t, 1)) >= row[a].cumsum(-1)).sum(-1)
            dest[i] = np.where(pick == 3, 0, ids[i, a, frame, pick.clip(max=2)])
            free[frame, dest[i]] = dest[i] == 0
            if step >= burn:
                r = weight[:, None] * row[:, -1]
                np.add.at(terminal[i], ids[i, :, -1], r)
                terminal[i, 0] += 1 - r.sum()
    return terminal / (sweeps - burn)


def main(root):
    result = []
    for meta, _, y, law, xy in samples(root, TEST, 4):
        # Match the reordered bank to decoder rows via its permutation.
        perm = meta["permutation"]
        w, ids, p = prepare(law)
        replicas = np.array(
            [
                simulate(
                    (w, ids, p), np.random.default_rng(137000 + 2 * len(result) + i)
                )[perm]
                for i in [0, 1]
            ]
        )
        q = replicas.mean(0)
        present = y > 0
        covered = present & (ids[perm, :, -1] == y[:, None, None]).any((1, 2))
        padded = np.pad(q, ((0, 0), (0, max(0, int(y.max()) + 1 - q.shape[1]))))
        correct = padded[np.arange(len(y)), y]
        pred = float(np.sum(1 - q[:, 0]))
        brier = float(np.mean(1 + (q * q).sum(1) - 2 * correct))
        f1 = float(2 * (correct * present).sum() / max(1e-15, pred + present.sum()))
        result.append(
            dict(
                k=meta["k"],
                u=meta["u"],
                n=len(y),
                true=int(present.sum()),
                covered=int(covered.sum()),
                pred=pred,
                f1=f1,
                brier=brier,
                disagreement=float(
                    np.mean(np.sum((replicas[0] - replicas[1]) ** 2, 1))
                ),
            )
        )
        if len(result) % 8 == 0:
            print(len(result), flush=True)
    (OUT / "refresh_paths.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    main(root)
