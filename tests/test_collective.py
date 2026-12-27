import unittest
import torch
from sbulm.collective import P, D, exact, gain, accepted, Move


class Collective(unittest.TestCase):
    def test_reverse_flows(self):
        self.assertEqual(len(P.unique(dim=0)), 140)
        m = torch.randn(
            3, 8, 8, generator=torch.Generator().manual_seed(991), dtype=torch.double
        )
        w = torch.tensor([[1.0, 0.3, 0.15], [0.5, -0.4, 0.2]], dtype=m.dtype)
        idx = (P.argsort(1)[:, None] == P).all(2).int().argmax(1)
        self.assertTrue(torch.equal(P[idx], P.argsort(1)))
        g = gain(m)
        alt = m[:, P]
        gr = gain(alt)
        a = accepted(g, gr, w)
        self.assertTrue((a.sum(1) < 1).all())
        from sbulm.collective import rates

        r = rates(gr, w)
        rev = r[:, torch.arange(len(P)), idx] / (
            1 + torch.maximum(r.sum(-1), rates(g, w).sum(-1, keepdim=True))
        )
        torch.testing.assert_close(a, rev * g.exp(), atol=1e-12, rtol=1e-10)

    def test_uniform_and_forced_cycles(self):
        torch.testing.assert_close(
            exact(torch.zeros(1, 8, 8)), torch.full((1, 64), 1 / 8)
        )
        m = (D[28].reshape(1, 8, 8) + torch.eye(8)) * 20
        # Only this three-cycle attains the conditional maximum.
        torch.testing.assert_close(exact(m), D[28:29] + torch.eye(8).flatten())
        step = Move()
        h, count = step(
            m.repeat(64, 1, 1),
            torch.arange(8).expand(64, 8),
            torch.Generator().manual_seed(33),
            torch.tensor([[-5.0, 0, 0], [6.0, 0, 0]]),
        )
        self.assertGreater(step.triples, 0)
        self.assertTrue(torch.equal(h.sort(1).values, torch.arange(8).expand(64, 8)))
