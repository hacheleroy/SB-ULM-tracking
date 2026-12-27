"""Exploratory initialization by two-sided maximum-weight assignment."""

from pathlib import Path
import json, sys, time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from .budget16 import lc, tl, OUT, scenes, initialize, Blocks


def map_move(m, h, rng, w):
    # Deterministic warm start. This step is excluded from stationary sampling.
    ix = np.stack([linear_sum_assignment(x.T, maximize=True)[1] for x in m.numpy()])
    updated = h.gather(1, torch.from_numpy(ix))
    return updated, int((updated != h).any(1).sum())


def run(folder, mouse):
    pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    y, v, ids = scenes(pool, 61000 + mouse)
    params = json.loads((folder / "motion_fit.json").read_text())
    w = json.loads((OUT / "cycles.json").read_text())
    weights = torch.tensor(w["weights"], dtype=torch.double)
    h = initialize(y, v, 62000 + mouse)
    result = torch.load(folder / f"scale{mouse}.pt", weights_only=True)
    assert torch.equal(result["truth"], ids[:, -1]) and torch.equal(
        h[:, -1], result["init"]
    )
    for key, step, pars in [
        ("WarmPairs", tl.move, torch.tensor(w["pair_weights"], dtype=torch.double)),
        ("WarmBlocks", Blocks(None), weights),
        ("MAP", map_move, weights),
    ]:
        rng = torch.Generator().manual_seed(63000 + mouse)
        z = h
        frames = []
        elapsed = 0
        for j in range(64):
            cpu = time.process_time()
            z, num = tl.sweep(
                y,
                v,
                z,
                params,
                rng,
                bool(j % 2),
                pars,
                step=map_move if j < 2 else step,
            )
            elapsed += time.process_time() - cpu
            frames.append((elapsed, z[:, -1].clone(), num))
            if elapsed > result["budget"] and j >= 1:
                break
        result[key] = frames
        print(mouse, key, len(frames), round(elapsed, 3), flush=True)
    torch.save(result, folder / f"warm{mouse}.pt")


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
