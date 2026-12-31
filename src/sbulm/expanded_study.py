"""Evaluate the expanded generator on matched and shifted injections."""

import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from .expanded_generator import (
    encode,
    load,
    predict,
    scenes,
    TEST,
    OUT,
    read,
    prepare,
    simulate,
)
from .crowded_paths import acquire


def independent(model):
    w, ids, p = model
    n = len(w)
    q = np.zeros((n, int(ids.max()) + 1))
    np.add.at(
        q, (np.arange(n)[:, None, None], ids[:, :, -1]), w[:, :, None] * p[:, :, -1]
    )
    q[:, 0] = 1 - q.sum(1)
    return q


def evaluate(model, y, omitted, seed, free=False):
    if free:
        q = independent(model)
        gap = None
    else:
        a, b = [simulate(model, np.random.default_rng(seed + i)) for i in range(2)]
        gap = float(np.mean(((a - b) ** 2).sum(1)))
        q = (a + b) / 2
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
    if q.min() < -1e-6:
        raise ValueError("negative class mass")
    q = np.pad(q, ((0, 0), (0, max(0, int(y.max()) + 1 - q.shape[1]))))
    prob = q[np.arange(len(q)), y]
    pos = y > 0
    assigned = 1 - q[:, 0]
    detected = q.argmax(1) == y
    return dict(
        brier=float(np.mean(1 + (q * q).sum(1) - 2 * prob)),
        f1=float(2 * prob[pos].sum() / max(1.0e-10, assigned.sum() + pos.sum())),
        correct=float(prob[pos].sum()),
        pred=float(assigned.sum()),
        recovered=float(prob[omitted].sum()),
        wins=int(detected[omitted].sum()),
        matched_top=int(detected[pos].sum()),
        gap=gap,
    )


def recording(args):
    root, k, shift = args
    torch.set_num_threads(1)
    plain, boost = load(0), load(1)
    rows = []
    for meta, seeds, f, obs, y, law, missing in scenes(root, [k], 4, shift):
        a = encode(seeds, f, obs, 32)
        models = {"old": prepare(law), "boost": predict(boost, a)}
        if not shift:
            models.update(
                coarse=predict(plain, encode(seeds, f, obs, 16)),
                plain=predict(plain, a),
            )
        seed = 13800000 + k * 10000 + 100 * meta["n"] + 2 * meta["u"]
        scores = {
            key: evaluate(model, y[:, -1], missing, seed)
            for key, model in models.items()
        }
        scores["independent"] = evaluate(models["boost"], y[:, -1], missing, seed, True)
        rows.append(
            dict(
                **meta,
                matched=int((y[:, -1] > 0).sum()),
                missing=int(missing.sum()),
                scores=scores
            )
        )
    print(k, len(rows), flush=True)
    return rows


def main(root, shift, workers=4):
    with ProcessPoolExecutor(max_workers=workers) as p:
        rows = sum(p.map(recording, [(root, k, shift) for k in TEST]), [])
    if not shift:
        previous = [r for r in read("frontier_study") if r["split"] == "test"]
        for a, b in zip(rows, previous, strict=True):
            assert all(a[i] == b[i] for i in ["k", "n", "u", "width"])
            assert a["matched"] == b["exact"]["true"]
            assert a["matched"] - a["missing"] == b["exact"]["covered"]
    path = "expanded_shift" if shift else "expanded_study"
    (OUT / (path + ".json")).write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    main(root, "--shift" in sys.argv)
