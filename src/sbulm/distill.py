"""Compress finite MCMC runs by learning a distribution over short-run histories."""

from pathlib import Path
import json, sys, time
import numpy as np
import torch
from . import association_bridge as ab


def features(y, m, h, p):
    # Forward innovation and phase evidence for each whole trajectory bank.
    b, t, k, n = h.shape
    z, v = ab.align(
        y.double()[:, :, None].expand(-1, -1, k, -1, -1), m[:, :, None].expand_as(h), h
    )
    state = ab.initial(z[:, 0], p[0])
    ll = 0
    for i in range(t):
        pred = ab.predict(state, ab.dynamics(p))
        state, l = ab.observe(pred, z[:, i], v[:, i], 0.13**2)
        c = p[-1] / pred[-1]
        phase = (
            c * ((pred[-2] - z[:, i, ..., 2]).cos() - 1) - torch.special.i0e(c).log()
        )
        ll = ll + (l + v[:, i] * phase).sum(-1)
    hot = torch.nn.functional.one_hot(h[:, 15::16], n).float()
    agree = (hot * hot.mean(2, keepdim=True)).sum(-1)
    x = torch.stack([ll.float(), agree.mean((1, 3)), agree[:, -1].mean(-1)], -1)
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-4)


def bank(folder, mouse):
    p = json.loads((folder / "motion_fit.json").read_text())
    pool = ab.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    theta = torch.Tensor(
        json.loads((ab.OUT / "returns.json").read_text())["coefficients"]["Bridge IQ"]
    )
    seed = 27000 + mouse
    y, m, truth = ab.simulate(seed, 24, 128, pool)
    e = torch.randn(
        y[..., :2].shape, generator=torch.Generator().manual_seed(seed + 500)
    )
    y[..., :2] += (
        m[..., None] * e * np.sqrt((0.16 if mouse >= 17 else 0.13) ** 2 - 0.065**2)
    )
    start = time.perf_counter()
    h = ab.correct(
        y,
        m,
        ab.paths(y, m, theta, count=48, seed=seed + 100),
        torch.Tensor([0.5, 0.5, 1.0, 6.66, 0.5]),
    )
    rng = torch.Generator().manual_seed(seed + 200)
    state = dict(
        truth=truth[:, 15::16], visible=m[:, 15::16], init=time.perf_counter() - start
    )
    for j in range(16):
        h, _ = ab.sweep(y, m, h, p, rng, bool(j % 2))
        if j in (1, 3, 7, 15):
            step = (j + 1) // 2
            state[step] = h[:, 15::16].clone()
            state[f"t{step}"] = time.perf_counter() - start
            print(mouse, step, state[f"t{step}"], flush=True)
            if step == 1:
                now = time.perf_counter()
                state["x"] = features(y, m, h[:, :, :24], p)
                state["extra"] = time.perf_counter() - now
                start += state["extra"]
    torch.save(state, folder / f"bank{mouse}.pt")


if __name__ == "__main__":
    bank(Path(sys.argv[1]), int(sys.argv[2]))
