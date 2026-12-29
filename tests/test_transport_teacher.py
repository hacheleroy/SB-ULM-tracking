import unittest
import torch
from sbulm.transport_teacher import (
    scenes,
    factors,
    initial,
    exact,
    messages,
    neighbors,
    identities,
    flow,
    Velocity,
    K,
    gibbs,
)


class Transport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(540)
        self.u, self.p = factors(scenes(2, 541, 5))

    def test_exact(self):
        u, p = self.u[:, :2], self.p[:, :1]
        q = (
            (u[:, 0, :, None] + p[:, 0] + u[:, 1, None, :])
            .flatten(1)
            .softmax(-1)
            .view(2, K, K)
        )
        torch.testing.assert_close(
            messages(u, p)[:, 1].exp(), q.sum(1), atol=2e-5, rtol=1.0e-5
        )
        h = exact(u, p, 4000)
        z = torch.bincount(h[0, :, 0] * K + h[0, :, 1], minlength=K * K) / 4000
        self.assertLess(float((z - q[0].flatten()).abs().sum()), 0.07)

    def test_conditionals(self):
        h = initial(self.u, 3)
        z = neighbors(self.p, h)
        torch.testing.assert_close(
            z[0, 1, 1], self.p[0, 0, h[0, 1, 0]] + self.p[0, 1, :, h[0, 1, 2]]
        )

    def test_transport(self):
        a = flow(Velocity(), self.u, self.p, 5, 4)
        for k in (a, gibbs(self.u, self.p, a)):
            x = identities(k)
            torch.testing.assert_close(x.sort(-1).values, torch.arange(4).expand_as(x))
