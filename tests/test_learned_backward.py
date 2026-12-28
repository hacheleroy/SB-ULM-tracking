import unittest
import torch
from sbulm.learned_backward import distances, flux, logits, transition


class Kernel(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[0.1, 0.55, -0.4, -torch.inf]], dtype=torch.double)
        self.d = distances(
            torch.tensor([[[0, 1, 2], [1, 0, 2], [2, 1, 0], [1, 2, 0]]]),
            torch.tensor([[True, True, False]]),
        )
        self.w = torch.tensor([0.1, 1.3, 1.1], dtype=torch.double, requires_grad=True)

    def test_exact_balance(self):
        p = self.z.softmax(-1)[0]
        F = flux(self.z, self.d, self.w)[0]
        q = logits(self.z[:, None], self.d, self.w).softmax(-1)[0]
        self.assertEqual(self.d[0, 0, 2].item(), 1)
        for i in range(3):
            for j in range(3):
                a = p[i] * q[i, j]
                b = p[j] * q[j, i]
                torch.testing.assert_close(F[i, j], a * (b / a).clamp_max(1))
        M = F[:3, :3] / p[:3, None]
        M = M + torch.diag(1 - M.sum(-1))
        torch.testing.assert_close(p[:3] @ M, p[:3])
        self.assertTrue((F[:, 3] == 0).all())
        (F * self.d[0]).sum().backward()
        self.assertTrue(torch.isfinite(self.w.grad).all())

    def test_sample(self):
        N = 12000
        rng = torch.Generator().manual_seed(7)
        old = torch.zeros(N, 1, dtype=torch.long)
        h = transition(
            self.z[:, None].expand(N, 1, -1),
            self.d.expand(N, -1, -1),
            old,
            self.w.detach(),
            rng,
            True,
        )
        exact = flux(self.z, self.d, self.w)[0, 0] / self.z.softmax(-1)[0, 0]
        observed = torch.bincount(h.flatten(), minlength=4) / N
        torch.testing.assert_close(
            observed[1:].double(), exact[1:], atol=0.015, rtol=0.0
        )
