import itertools
import unittest
import torch
from sbulm.global_cut import Whole, features, log_q


class GlobalCutTest(unittest.TestCase):
    def test_balance(self):
        # Nontrivial fixed order, exhaustive independence transitions.
        m = torch.randn(
            (1, 4, 4), generator=torch.Generator().manual_seed(33), dtype=torch.double
        )
        p = torch.tensor(list(itertools.permutations(range(4))))
        order = torch.tensor([2, 0, 3, 1])
        coeff = m.new_tensor([0.02, -0.5, 0.7])
        q = log_q(
            (features(m) @ coeff)[:, order].expand(len(p), -1, -1), p[:, order]
        ).exp()
        self.assertAlmostEqual(q.sum().item(), 1)
        rev = log_q((features(m[0, p]) @ coeff)[:, order], order.expand_as(p)).exp()
        torch.testing.assert_close(q, rev)
        target = m[0, p].diagonal(dim1=1, dim2=2).sum(-1).softmax(0)
        w = target / q
        flux = target[:, None] * q[None, :] * (w[None, :] / w[:, None]).clamp(max=1)
        torch.testing.assert_close(flux, flux.T)

    def test_mobility(self):
        m = torch.zeros((200, 16, 16), dtype=torch.double)
        move = Whole(m.new_tensor([0, 0, 1]))
        p, n = move(
            m, torch.arange(16).expand(200, -1), torch.Generator().manual_seed(1), None
        )
        self.assertEqual(n, 200)
        self.assertGreater(int(move.sizes[4:].sum()), 190)
        torch.testing.assert_close(p.sort(1).values, torch.arange(16).expand_as(p))

    def test_target(self):
        m = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.double).expand(
            20000, -1, -1
        )
        h = torch.arange(2).expand(len(m), -1)
        move = Whole(m.new_zeros(3))
        _, n = move(m, h, torch.Generator().manual_seed(222), None)
        self.assertAlmostEqual(
            n / len(m), 0.5 * torch.exp(torch.tensor(-2.0)).item(), delta=0.009
        )
