"""Exact references across 16 and 32 simultaneous injections."""

import sys, time, json
from pathlib import Path
import numpy as np
from .frontier import contract
from .crowded_paths import (
    M,
    OUT,
    bank,
    conflicts,
    samples,
    order,
    local,
    draw,
    TEST,
    acquire,
)


def fixed_velocity(law, rng):
    # Evaluate one full 33-velocity decoder draw, without a path bank.
    # This is an exact conditional calculation given the velocity vector.
    w, b, ds = law
    v = draw(rng.random(len(w)), w)
    i = np.arange(len(w))
    counts = []
    logs = []
    for h, d in enumerate(ds):
        j, p, _ = local(d[i, v], b[i, v, h], h)
        candidates = np.column_stack([np.zeros(len(w), int), j])
        weights = np.column_stack([1 - p.sum(1), p])
        blocks = conflicts(candidates[..., None])
        ix = order(blocks)
        z, q, s = contract(blocks[ix][:, :, ix], weights[ix])
        logs.append(np.log(z))
        counts.append(max(s))
    return dict(max_states=max(counts), log_z=sum(logs))


def attempt(blocks, ix, cap):
    n, m, _ = blocks.shape
    start = time.process_time()
    try:
        z, q, s = contract(blocks[ix][:, :, ix], np.full((n, m), 1 / m), cap)
    except OverflowError:
        return dict(censored=True, ms=1000 * (time.process_time() - start)), None
    elapsed = 1000 * (time.process_time() - start)
    return (
        dict(censored=False, ms=elapsed, peak=max(s), states=sum(s), z=z),
        q[np.argsort(ix)],
    )


def stats(q, p, y):
    # Path multiplicities remain part of the empirical target.
    hit = (p[:, :, -1] == y[:, None]) & (y[:, None] > 0)
    present = y > 0
    pred = (q * (p[:, :, -1] > 0)).sum()
    same = p[:, :, -1, None] == p[:, None, :, -1]
    correct = p[:, :, -1] == y[:, None]
    return dict(
        true=int(present.sum()),
        covered=int(hit.any(1).sum()),
        tp=float((q * hit).sum()),
        pred=float(pred),
        brier=float(
            np.mean(
                1 - 2 * (q * correct).sum(1) + np.einsum("ij,ijk,ik->i", q, same, q)
            )
        ),
        f1=float(2 * (q * hit).sum() / max(1e-15, pred + present.sum())),
    )


def main(root):
    out = []
    for ids, count, section in [
        ([10, 11], 6, "train"),
        ([12], 6, "dev"),
        (TEST, 4, "test"),
    ]:
        for r, p, y, law, xy in samples(root, ids, count):
            rng = np.random.default_rng(1360000 + r["k"] * 1000 + 20 * r["n"] + r["u"])
            n = r["n"]
            r["split"] = section
            r.pop("permutation")
            r["conditioned"] = fixed_velocity(law, rng)
            b = conflicts(p)
            r["edges"] = int(b.any(1).sum() // 2)
            r["random"], q0 = attempt(b, rng.permutation(n), 4000)
            r["greedy"], q = attempt(b, np.arange(n), 30000)
            r["cost"] = r["greedy"]["ms"]
            if q is None:
                for ang in np.arange(8) * np.pi / 4:
                    ix = np.argsort(xy @ [np.sin(ang), np.cos(ang)])
                    r["retry"], q = attempt(b, ix, 30000)
                    r["cost"] += r["retry"]["ms"]
                    if q is not None:
                        break
            if q is not None:
                if q0 is not None:
                    np.testing.assert_allclose(q, q0, atol=1e-10)
                np.testing.assert_allclose(q.sum(1), 1.0, atol=1e-8)
                r["exact"] = stats(q, p, y)
                r["free"] = stats(np.full_like(q, 1 / M), p, y)
                r["reference"] = q.tolist()
            r["paths"] = p.tolist()
            r["endpoints"] = y.tolist()
            # Wider empirical support with the same decoder, fresh draws.
            big, _ = bank(law, rng, 12)
            big = conflicts(big)
            r["stress"], _ = attempt(big, order(big), 4000)
            out.append(r)
            print(
                len(out),
                section,
                r["k"],
                n,
                r["u"],
                r["greedy"].get("peak"),
                q is not None,
                round(r["cost"]),
                flush=True,
            )
    (OUT / "frontier_study.json").write_text(
        json.dumps(out, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    acquire(root)
    main(root)
