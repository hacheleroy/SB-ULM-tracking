import unittest
import torch
from sbulm.overlap_posterior import render, Joint, draw, ordered


class TestOverlap(unittest.TestCase):
    def test_coherent_null(self):
        y = render(torch.zeros(1, 12, 2, 2), torch.tensor([1j, -1j]), torch.ones(2))
        self.assertEqual(y.abs().max().item(), 0)

    def test_phase_and_gradients(self):
        torch.manual_seed(7)
        net = Joint()
        y = torch.randn(3, 12, 16, 16, dtype=torch.cfloat)
        m, s, l = net(y)
        m.retain_grad()
        l.sum().backward()
        self.assertGreater(m.grad.abs().sum().item(), 0)
        self.assertTrue((s > 0).all())
        for a, b in zip((m, s, l), net(1j * y)):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(
            m, net(y * torch.exp(1j * torch.arange(12)[:, None, None]))[0]
        )

    def test_draw_whole_paths(self):
        x = torch.arange(96.0).view(2, 12, 2, 2)
        b = torch.tensor([False, True])
        truth = ordered(x, b)
        torch.testing.assert_close(truth[1, 6:], x[1, 6:].flip(1))
        torch.testing.assert_close(
            draw((x, 0 * x, 200 * b.float() - 100), 3), truth.expand(3, -1, -1, -1, -1)
        )
