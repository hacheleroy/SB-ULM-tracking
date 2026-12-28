import unittest
import torch
from sbulm.multi_time import features, patterns, conditional, step, logscore, ab


class Orbit(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(35)
        self.x = torch.randn(11, 3, 2, 3, dtype=torch.double) * 0.12
        self.m = torch.rand(11, 3, 2) > 0.15
        self.m[[0, -1]] = True
        self.r = torch.full((3,), 0.13**2, dtype=torch.double)
        self.p = [0.44, 0.125, 0.98, 7.9]

    def test_invariant_and_orbit(self):
        x, m = self.x, self.m
        f = patterns(11, torch.tensor([1, 4, 6]))
        p = conditional(x, m, self.r, self.p, f)
        for k in range(8):
            b = f[:, :, k, None]
            y = torch.where(b[..., None], x.flip(2), x)
            v = torch.where(b, m.flip(2), m)
            torch.testing.assert_close(features(x, m), features(y, v))
            q = conditional(y, v, self.r, self.p, f)
            torch.testing.assert_close(q, p[:, torch.arange(8) ^ k])
            torch.testing.assert_close(q[:, 0], p[:, k])

    def test_one_cut(self):
        # The odds of a pure suffix swap must agree with the two-filter formula.
        x, m, r, p = self.x, self.m, self.r[:, None], self.p
        l = ab.initial(x[0], p[0])
        b = ab.initial(x[-1], p[0])
        for i in range(5):
            l, _ = ab.observe(ab.predict(l, ab.dynamics(p)), x[i], m[i], r)
        for i in range(10, 4, -1):
            b, _ = ab.observe(ab.predict(b, ab.dynamics(p, True)), x[i], m[i], r)
        a = ab.joins(ab.predict(l, ab.dynamics(p)), b, p)
        delta = a[:, 0, 1] + a[:, 1, 0] - a[:, 0, 0] - a[:, 1, 1]
        y = x.clone()
        v = m.clone()
        y[5:] = x[5:].flip(2)
        v[5:] = m[5:].flip(2)
        torch.testing.assert_close(
            logscore(y, v, r, p) - logscore(x, m, r, p), delta, rtol=1e-6, atol=1e-6
        )

    def test_batch_and_anchor(self):
        y = torch.randn(2, 12, 8, 3) * 0.1
        vis = torch.ones(2, 12, 8, dtype=torch.bool)
        h = torch.arange(8).expand(2, 12, 3, 8).clone()
        g = torch.Generator().manual_seed(134)
        z, _ = step(y, vis, h, self.p, g, "Uniform", None)
        self.assertTrue(torch.equal(z.sort(-1).values, h))
        self.assertTrue(torch.equal(z[:, 0], h[:, 0]))
