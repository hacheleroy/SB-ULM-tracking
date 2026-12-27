"""Learn a short tempered path for a cut and correct the entire proposal."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
from .mode_start import tl, OUT, lc, scenes, initialize, map_move, MODES, allocate
from .global_cut import Whole

BUDGET = 5.0
OPTIONS = [0.15, 0.35, 0.55, 0.75, 0.95]
NAMES = ["Pair", "Triple", "Temper", "Whole", "MAP"]


def lightness(m):
    # Invariant to the current assignment (row permutation).
    return (1 - m.softmax(1).square().sum(1)).mean(1)


def path(m, rng, w, beta):
    identity = torch.arange(m.shape[-1]).expand(m.shape[:2])
    perm = identity
    log_ratio = torch.zeros(len(m), dtype=m.dtype)
    # Each pair kernel is reversible for exp(b * score). The palindrome
    # gives the same temperatures on the reversed path, including self loops.
    mid = (1 + beta) / 2
    for b in [mid, beta, mid]:
        a = m.gather(1, perm[:, :, None].expand_as(m))
        step, _ = tl.move(a * b[:, None, None], identity, rng, w)
        gain = (
            a.gather(1, step[:, None, :]).squeeze(1) - a.diagonal(dim1=1, dim2=2)
        ).sum(1)
        log_ratio += (1 - b) * gain
        perm = perm.gather(1, step)
    return perm, log_ratio.clamp_max(0).exp()


class Bridge:
    def __init__(self, policy=None):
        self.policy = policy
        self.sizes = torch.zeros(17, dtype=torch.long)
        self.proposed = 0

    def __call__(self, m, h, rng, w):
        if self.policy is None:
            beta = m.new_ones(len(m))
        else:
            cuts, values = self.policy
            beta = values[torch.bucketize(lightness(m), cuts)]
        p, prob = path(m, rng, w, beta)
        self.proposed += int((p != torch.arange(h.shape[1])).any(1).sum())
        take = torch.rand(len(m), generator=rng, dtype=m.dtype) < prob
        z = torch.where(take[:, None], h.gather(1, p), h)
        sizes = (z != h).sum(1)
        self.sizes += torch.bincount(sizes, minlength=17)
        return z, int((sizes > 0).sum())


def batch(folder, mouse, seed, weights):
    pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
    y, v, truth = scenes(pool, seed + mouse)
    h = initialize(y, v, seed + 100 + mouse)
    par = json.loads((folder / "motion_fit.json").read_text())
    w = np.asarray(json.loads((folder / "mode_weights.json").read_text()))
    ix = allocate(w, len(y), seed + 200 + mouse)
    strength, temp = torch.tensor(MODES, dtype=torch.double)[ix.flatten()].T[
        :, :, None, None
    ]

    def noisy(m, current, rng, w):
        return map_move(
            m - temp * torch.empty_like(m).exponential_(generator=rng).log(),
            current,
            rng,
            w,
        )

    rng = torch.Generator().manual_seed(seed + 300 + mouse)
    for rev in [False, True]:
        h, _ = tl.sweep(
            y, v, h, par[:3] + [par[-1] * strength], rng, rev, weights, step=noisy
        )
    return y, v, truth[:, -1], h, par


def train(folder, w):
    data = []
    rng = torch.Generator().manual_seed(115)
    for mouse in [10, 11, 12]:
        y, v, _, h, par = batch(folder, mouse, 90100, w)
        tl.sweep(y, v, h, par, rng, False, w, data)
    x = torch.cat(data).double()
    q = lightness(x)
    cuts = torch.quantile(q, x.new_tensor([0.25, 0.5, 0.75]))
    group = torch.bucketize(q, cuts)
    rewards = []
    for b in OPTIONS:
        rng.manual_seed(8267)
        draws = []
        for _ in range(3):
            scores = []
            for m in x.split(1024):
                p, prob = path(m, rng, w, m.new_full((len(m),), b))
                n = (p != torch.arange(16)).sum(1)
                scores.append(prob * n.square())
            draws.append(torch.cat(scores))
        r = torch.stack(draws).mean(0)
        rewards.append([r[group == j].mean().item() for j in range(4)])
    values = x.new_tensor(OPTIONS)[torch.tensor(rewards).argmax(0)]
    fit = dict(
        cuts=cuts.tolist(),
        beta=values.tolist(),
        options=OPTIONS,
        rewards=rewards,
        training_cuts=len(x),
    )
    print(fit, flush=True)
    (folder / "schedule.json").write_text(json.dumps(fit))
    return cuts, values


def main(folder):
    assert torch.get_num_threads() == 1
    w = torch.tensor(
        json.loads((OUT / "cycles.json").read_text())["pair_weights"],
        dtype=torch.double,
    )
    policy = train(folder, w)
    coef = torch.tensor(
        json.loads((OUT / "global_cut.json").read_text())["weights"]["whole"],
        dtype=torch.double,
    )
    for mouse in range(14, 20):
        y, v, truth, h, par = batch(folder, mouse, 92100, w)
        row = dict(truth=truth, start=h[:, -1].clone())
        methods = dict(
            Pair=tl.move,
            Triple=Bridge(),
            Temper=Bridge(policy),
            Whole=Whole(coef),
            MAP=map_move,
        )
        for name in NAMES[mouse % 5 :] + NAMES[: mouse % 5]:
            move = methods[name]
            z = h
            rng = torch.Generator().manual_seed(93400 + mouse)
            elapsed = 0.0
            row[name] = []
            for j in range(20):
                t = time.process_time()
                z, count = tl.sweep(y, v, z, par, rng, bool(j % 2), w, step=move)
                elapsed += time.process_time() - t
                sizes = move.sizes.clone() if hasattr(move, "sizes") else None
                row[name].append(
                    (
                        elapsed,
                        z[:, -1].clone(),
                        count,
                        sizes,
                        getattr(move, "proposed", 0),
                    )
                )
                if elapsed > BUDGET and j >= 2:
                    break
            print(mouse, name, j + 1, round(elapsed, 2), flush=True)
        torch.save(row, folder / f"temper{mouse}.pt")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
