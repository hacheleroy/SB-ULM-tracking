"""Enumerate the conditional law at a cut, including the clock self-loop."""

import itertools
import torch
from sbulm.when_pair import tl, policy, prob, features


def verify(fit):
    w = torch.tensor(fit["pair"], dtype=torch.double)
    p = torch.tensor(list(itertools.permutations(range(4))))
    flips = []
    for i, j in itertools.combinations(range(4), 2):
        v = p.clone()
        v[:, i], v[:, j] = p[:, j], p[:, i]
        flips.append((v[:, None] == p[None]).all(2).long().argmax(1))
    alt = torch.stack(flips, 1)
    g = torch.Generator().manual_seed(74)
    worst = 0.0
    for _ in range(64):
        m = torch.randn((4, 4), generator=g, dtype=torch.double)[p]
        pi = m.diagonal(dim1=1, dim2=2).sum(1).softmax(0)
        a = tl.accepted(m, w)
        P = torch.diag(1 - a.sum(1)).scatter(1, alt, a)
        u = prob(m, policy(fit))
        assert torch.all(u == u[0])
        K = (1 - u[:, None]) * torch.eye(24) + u[:, None] * (P @ P @ P)
        assert torch.allclose(K.sum(1), torch.ones_like(u)) and K.min() >= -1e-14
        flux = pi[:, None] * K
        worst = max(
            worst,
            float((flux - flux.T).abs().max()),
            float((pi @ K - pi).abs().sum() / 2),
        )
    assert worst < 1e-12
    return worst


import unittest


class NumericalTests(unittest.TestCase):
    def test_clock(self):
        import json
        from sbulm.when_pair import OUT

        verify(json.loads((OUT / "when_pair.json").read_text())["training"])
