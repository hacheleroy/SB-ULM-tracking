"""Fit a mixture of local assignment proposals, then restore the target kernel."""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import torch
from .budget16 import initialize, scenes, lc, tl, OUT
from .warm16 import map_move

# Phase concentration relative to fitted target, Gumbel scale in log-score units.
MODES = [(0.35, 0.2), (1.0, 0.0), (1.0, 0.45), (2.0, 0.2)]
K = 12


def mix_weights(p, truth):
    # p: [scene, detection, mode, identity]. Mild shrinkage to the uniform law.
    target = torch.nn.functional.one_hot(truth, 16).double().numpy()

    def loss(w):
        return ((np.einsum("ndmi,m->ndi", p, w) - target) ** 2).sum(
            -1
        ).mean() + 0.01 * np.sum((w - 0.25) ** 2)

    res = minimize(
        loss,
        np.ones(4) / 4,
        bounds=[(0, 1)] * 4,
        constraints=dict(type="eq", fun=lambda w: w.sum() - 1),
        tol=1e-10,
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x / res.x.sum()


def allocate(w, b, seed):
    # Stratified draws, with an independent ordering per scene.
    rng = np.random.default_rng(seed)
    u = (rng.random((b, 1)) + np.arange(K)) / K
    return np.stack([rng.permutation(row) for row in np.searchsorted(np.cumsum(w), u)])


def batch(folder, mouse, train):
    pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    seed = (71000 if train else 72000) + mouse
    y, v, truth = scenes(pool, seed)
    return (
        y,
        v,
        truth[:, -1],
        initialize(y, v, seed + 100),
        json.loads((folder / "motion_fit.json").read_text()),
    )


def run(batch, mouse, tag, w, steps=9):
    y, v, ids, h, par = batch
    weights = torch.tensor(
        json.loads((OUT / "cycles.json").read_text())["pair_weights"],
        dtype=torch.double,
    )
    rng = torch.Generator().manual_seed(74000 + mouse)
    noise = torch.Generator().manual_seed(75000 + mouse)
    elapsed = 0
    start = time.process_time()
    ix = allocate(w, len(y), 73000 + mouse)
    strength, temp = torch.tensor(MODES, dtype=torch.double)[ix.flatten()].T[
        :, :, None, None
    ]
    alt = par[:3] + [par[-1] * strength]

    def noisy(m, current, rng, w):
        e = -torch.empty_like(m).exponential_(generator=noise).log()
        return map_move(m + e * temp, current, rng, w)

    result = []
    z = h
    for j in range(steps):
        if j:
            start = time.process_time()
        if tag == "MAP" or (tag == "Warm" and j < 2):
            params, move = par, map_move
        elif j < 2:
            params, move = alt, noisy
        else:
            params, move = par, tl.move
        z, _ = tl.sweep(y, v, z, params, rng, bool(j % 2), weights, step=move)
        elapsed += time.process_time() - start
        result.append((elapsed, z[:, -1].clone()))
        if elapsed > 6 and j >= 3:
            break
    return result, ix


def train(folder):
    P = []
    Y = []
    for mouse in [10, 11, 12]:
        data = batch(folder, mouse, True)
        trials, ix = run(data, mouse, "Uniform", np.ones(4) / 4, 2)
        p = torch.nn.functional.one_hot(trials[-1][1], 16).double().numpy()
        a = np.eye(4)[ix]
        P.append(np.einsum("nkdi,nkm->ndmi", p, a) / a.sum(1)[:, None, :, None])
        Y.append(data[2])
    w = mix_weights(np.concatenate(P), torch.cat(Y))
    print(w, flush=True)
    (folder / "mode_weights.json").write_text(json.dumps(w.tolist()))


def evaluate(folder, mouse):
    data = batch(folder, mouse, False)
    w = np.array(json.loads((folder / "mode_weights.json").read_text()))
    tags = ["Warm", "Uniform", "Learned", "MAP"]
    r = {"truth": data[2]}
    for tag in tags[mouse % 4 :] + tags[: mouse % 4]:
        r[tag], _ = run(data, mouse, tag, w if tag == "Learned" else np.ones(4) / 4)
        print(mouse, tag, [round(t, 2) for t, _ in r[tag]], flush=True)
    torch.save(r, folder / f"modes{mouse}.pt")


if __name__ == "__main__":
    assert torch.get_num_threads() == 1
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        train(folder)
    else:
        evaluate(folder, int(sys.argv[2]))
