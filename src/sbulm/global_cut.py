"""Learn an independence proposal for a whole permutation at a temporal cut."""

import itertools
import json
from pathlib import Path
import sys
import time
import torch
import numpy as np
from .mode_start import tl, OUT, lc, scenes, initialize, map_move, MODES, allocate
from .mode_report import summarize


def features(m):
    # Work in [suffix, prefix] order. Row permutations of m simply
    # permute candidate prefixes, as required when evaluating the reverse law.
    a = m.transpose(1, 2).log_softmax(2)
    b = a.log_softmax(1).log_softmax(2)
    c = b
    for _ in range(4):
        c = c.log_softmax(1).log_softmax(2)
    return torch.stack((a, b, c), -1)


def log_q(score, p):
    used = torch.nn.functional.one_hot(p, p.shape[1]).bool()
    blocked = used.long().cumsum(1) - used.long()
    return (
        score.masked_fill(blocked.bool(), -torch.inf)
        .log_softmax(2)
        .gather(2, p[..., None])
        .sum((1, 2))
    )


def train(folder, warm=False):
    examples = []
    rng = torch.Generator().manual_seed(821)
    for mouse in [10, 11, 12]:
        params, y, vis, _, h = tl.setup(folder, mouse, True)
        if warm:
            for rev in [False, True]:
                h, _ = tl.sweep(
                    y, vis, h, params, rng, rev, torch.zeros(3), step=map_move
                )
        h, _ = tl.sweep(y, vis, h, params, rng, False, torch.zeros(3), examples)
    m = torch.cat(examples).double()
    m = m[tl.gains(m).amax(1) > -12]
    m = m[torch.randperm(len(m), generator=rng)[:1536]]
    m = m.gather(
        2, torch.rand((len(m), 8), generator=rng).argsort(1)[:, None, :].expand_as(m)
    )
    perms = torch.tensor(list(itertools.permutations(range(8))))
    bank = torch.nn.functional.one_hot(perms, 8).flatten(1).double()
    # One independent exact target draw per training cut via Gumbel max.
    labels = []
    for x in m.split(64):
        logits = x.transpose(1, 2).flatten(1) @ bank.T
        labels.append(
            perms[
                (
                    logits - torch.empty_like(logits).exponential_(generator=rng).log()
                ).argmax(1)
            ]
        )
    labels = torch.cat(labels)
    X = features(m)
    w = torch.tensor([0.0, 0.0, 1.0], dtype=m.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([w], line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        s = -log_q(X @ w, labels).mean() + 0.002 * w.square().sum()
        s.backward()
        return s

    opt.step(loss)
    print(w, flush=True)
    return w.detach()


class Whole:
    def __init__(self, coef):
        self.coef = coef
        self.sizes = torch.zeros(17, dtype=torch.long)

    def __call__(self, m, h, rng, w):
        b, n = h.shape
        order = torch.rand(h.shape, generator=rng).argsort(1)
        score = (features(m) @ self.coef).gather(1, order[..., None].expand_as(m))
        g = score - torch.empty_like(score).exponential_(generator=rng).log()
        mask = torch.zeros_like(h, dtype=torch.bool)
        sample = torch.empty_like(h)
        for j in range(n):
            idx = g[:, j].masked_fill(mask, -torch.inf).argmax(1, keepdim=True)
            mask.scatter_(1, idx, True)
            sample[:, j : j + 1] = idx
        p = torch.empty_like(h).scatter_(1, order, sample)
        delta = (
            m.gather(1, p[:, None, :]).squeeze(1) - m.diagonal(dim1=1, dim2=2)
        ).sum(1)
        log_a = delta + log_q(score, order) - log_q(score, sample)
        accept = torch.rand(b, dtype=m.dtype, generator=rng).log() < log_a
        new = torch.where(accept[:, None], h.gather(1, p), h)
        sizes = (new != h).sum(1)
        self.sizes += torch.bincount(sizes, minlength=17)
        return new, int((sizes > 0).sum())


def main(folder, warm=False):
    coef = train(folder, warm)
    name_prefix = "post" if warm else "whole"
    weights = torch.tensor(
        json.loads((OUT / "cycles.json").read_text())["pair_weights"],
        dtype=torch.double,
    )
    w = np.array(json.loads((folder / "mode_weights.json").read_text()))
    records = []
    for mouse in range(14, 20):
        pool = lc.phases(np.load(folder / f"iq{mouse}.npy"), 3)[0]
        y, v, truth = scenes(pool, 83000 + mouse)
        initial = initialize(y, v, 84000 + mouse)
        par = json.loads((folder / "motion_fit.json").read_text())
        # Same randomized mixture as mode_start. Retain full histories.
        ix = allocate(w, len(y), 85000 + mouse)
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

        rng = torch.Generator().manual_seed(86000 + mouse)
        for rev in [False, True]:
            initial, _ = tl.sweep(
                y,
                v,
                initial,
                par[:3] + [par[-1] * strength],
                rng,
                rev,
                weights,
                step=noisy,
            )
        row = dict(truth=truth[:, -1], start=initial[:, -1].clone())
        for name, move in (
            [("Post", Whole(coef))]
            if warm
            else [
                ("Pairs", tl.move),
                ("Balanced", Whole(torch.tensor([0.0, 0.0, 1.0], dtype=torch.double))),
                ("Learned", Whole(coef)),
                ("MAP", map_move),
            ]
        ):
            h = initial
            rng = torch.Generator().manual_seed(87000 + mouse)
            start = time.process_time()
            row[name] = []
            for j in range(4):
                h, count = tl.sweep(y, v, h, par, rng, bool(j % 2), weights, step=move)
                row[name].append((time.process_time() - start, h[:, -1].clone(), count))
            if isinstance(move, Whole):
                row[name + "_sizes"] = move.sizes.tolist()
            print(
                mouse,
                name,
                row[name][-1][0],
                summarize(h[:, -1], truth[:, -1])["brier"],
                flush=True,
            )
        records.append(row)
        torch.save(records, folder / (name_prefix + ".pt"))
        (folder / (name_prefix + "_weights.json")).write_text(json.dumps(coef.tolist()))


if __name__ == "__main__":
    assert torch.get_num_threads() == 1
    main(Path(sys.argv[1]), "--post" in sys.argv)
