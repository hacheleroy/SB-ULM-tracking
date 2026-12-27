import unittest
import torch
from sbulm.distill_eval import predict, marginals, loss


class Histories(unittest.TestCase):
    def test_conservation_and_permutation(self):
        g = torch.Generator().manual_seed(8)
        h = torch.rand(5, 8, 24, 8, generator=g).argsort(-1)
        x = torch.randn(5, 24, 3, generator=g)
        net = torch.nn.Linear(3, 1)
        p, ess = predict(h, x, net)
        self.assertTrue(((ess >= 1) & (ess <= 24.001)).all())
        for a in (p.sum(-1), p.sum(-2)):
            torch.testing.assert_close(a, torch.ones_like(a))
        torch.testing.assert_close(p, predict(h.flip(2), x.flip(1), net)[0])
        torch.testing.assert_close(marginals(h), predict(h, x * 0, net)[0])

    def test_mask(self):
        v = torch.ones(2, 8, 8, dtype=torch.bool)
        v[:, 0] = False
        p = torch.zeros(2, 8, 8, 8)
        q = p.clone()
        q[:, 0] = 1
        self.assertEqual(loss(p, q, v), 0)
