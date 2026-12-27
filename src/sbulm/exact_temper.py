"""Enumerate four-track tempered paths to separate mobility from correctness."""

import itertools, json
import torch
import numpy as np
from .tempered_cut import tl, OUT

P = torch.tensor(list(itertools.permutations(range(4))))
I, J = torch.triu_indices(4, 4, 1)
S = torch.arange(4).repeat(6, 1)
S[torch.arange(6), I] = J
S[torch.arange(6), J] = I
DEST = (P[:, S][:, :, None, :] == P[None, None]).all(-1).long().argmax(2)


def exact(m, w, beta):
    score = m[P].diagonal(dim1=1, dim2=2).sum(1)
    target = score.softmax(0)

    def kernel(b):
        a = tl.accepted(m[P] * b, w)
        return m.new_zeros(24, 24).scatter_(1, DEST, a) + torch.diag(1 - a.sum(1))

    h = kernel((1 + beta) / 2)
    g = kernel(beta)
    raw = h @ g @ h
    d = score[None, :] - score[:, None]
    log_ratio = (1 - beta) * (
        0.5 * d[:, :, None, None] + d[None, :, :, None] + 0.5 * d[None, None, :, :]
    )
    paths = h[:, :, None, None] * g[None, :, :, None] * h[None, None, :, :]
    corrected = (paths * log_ratio.clamp_max(0).exp()).sum((1, 2))
    corrected += torch.diag(1 - corrected.sum(1))
    torch.testing.assert_close(target @ corrected, target, atol=1e-12, rtol=1e-12)

    def tv(row):
        return (row - target).abs().sum().item() / 2

    mode = int(score.argmax())
    return [
        tv(target @ raw),
        tv(target @ corrected),
        tv(corrected[mode]),
        tv(corrected.matrix_power(5)[mode]),
    ]


def study():
    w = torch.tensor(
        json.loads((OUT / "cycles.json").read_text())["pair_weights"],
        dtype=torch.double,
    )
    m = (
        torch.randn(
            64, 4, 4, dtype=w.dtype, generator=torch.Generator().manual_seed(153)
        )
        * 2
    )
    return {
        str(b): dict(
            zip(
                ["raw_drift", "corrected_drift", "one_from_MAP", "five_from_MAP"],
                np.mean([exact(x, w, b) for x in m], axis=0).tolist(),
            )
        )
        for b in [0.35, 0.95, 1.0]
    }


if __name__ == "__main__":
    print(study())
