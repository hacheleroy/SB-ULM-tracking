import unittest
from itertools import permutations
import torch
from sbulm.transition_learning import accepted, move, gains
from sbulm.association_bridge import transition


class Kernel(unittest.TestCase):
    def test_exact_balance(self):
        p = torch.tensor(list(permutations(range(4))))
        m = torch.randn(
            4, 4, generator=torch.Generator().manual_seed(7), dtype=torch.float64
        )[p]
        w = torch.tensor([3.1, 0.7, 0.15], dtype=m.dtype, requires_grad=True)
        a = accepted(m, w)
        self.assertTrue(((a >= 0) & (a <= 1)).all())
        self.assertTrue((a.sum(-1) < 1).all())
        prob = m.diagonal(dim1=1, dim2=2).sum(-1).softmax(0)
        for k, (i, j) in enumerate(torch.triu_indices(4, 4, 1).T):
            rev = p.clone()
            rev[:, i], rev[:, j] = p[:, j], p[:, i]
            idx = (rev[:, None] == p).all(-1).int().argmax(1)
            torch.testing.assert_close(
                prob * a[:, k], prob[idx] * a[idx, k], rtol=1e-10, atol=1e-12
            )
        a.mean().backward()
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_zero_recovers_barker(self):
        rng = torch.Generator().manual_seed(78)
        p = torch.rand(100, 8, generator=rng).argsort(1)
        l = torch.randn(100, 8, 8, generator=rng, dtype=torch.float64)
        m = l.gather(1, p[:, :, None].expand_as(l))
        q, _ = move(m, p, torch.Generator().manual_seed(66), torch.zeros(3))
        torch.testing.assert_close(
            q, transition(l, p, torch.Generator().manual_seed(66))
        )
