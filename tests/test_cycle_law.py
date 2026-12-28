import unittest
import torch
from sbulm.cycle_law import BANK, KIND, REL, transition, table, draw


class Compatible(unittest.TestCase):
    def test_types(self):
        self.assertEqual(torch.bincount(KIND[0]).tolist(), [1, 6, 8, 3, 6])
        self.assertTrue(torch.equal(KIND, KIND.T))
        self.assertTrue(
            torch.equal(
                BANK[:, None].expand_as(REL).gather(2, REL), BANK[None].expand_as(REL)
            )
        )

    def test_balance(self):
        a = torch.randn(
            1, 4, 4, dtype=torch.double, generator=torch.Generator().manual_seed(7)
        )
        p, _ = table(a.expand(24, -1, -1), BANK, torch.arange(4).expand(24, 1, 4))
        w = torch.tensor([0.06, 0.7, 0.95, 0.3, 0.85], dtype=torch.double)[KIND]
        q = transition(p, w)[:, 0]
        dest = BANK[:, None].expand_as(REL).gather(2, BANK[None].expand_as(REL))
        ix = (dest[:, :, None] == BANK[None, None]).all(-1).long().argmax(-1)
        flow = p[0, 0, :, None] * torch.zeros_like(q).scatter(1, ix, q)
        torch.testing.assert_close(flow, flow.T, atol=1e-13, rtol=0.0)
        torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]))
        torch.testing.assert_close(transition(p, torch.ones_like(w)), p)

    def test_disjoint(self):
        gen = torch.Generator().manual_seed(42)
        m = torch.randn(100, 16, 16, generator=gen, dtype=torch.double)
        i = torch.arange(16).expand(100, 16)
        x = draw(m, i, None, gen, torch.ones_like(KIND, dtype=torch.double))
        self.assertTrue(torch.equal(i, x.sort(1).values))
