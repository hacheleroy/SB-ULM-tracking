import unittest
import numpy as np
import torch
from sbulm.long_crowd import N, simulate, initial, update, score, paths, balance


class Checks(unittest.TestCase):
    def setUp(self):
        self.x, self.v, self.ids = simulate(7, 4, 36, [np.arange(4) * 0.1])
        self.theta = torch.tensor([-2.0, -1.0, -5.0, -3.0, -1.0])

    def test_return(self):
        h = self.ids[:, :, None].expand(-1, -1, 3, -1)
        r = score(h, self.v, self.ids)
        self.assertGreater(r["returns"], 0)
        self.assertEqual(r["link_mass"], 1)
        self.assertEqual(r["final_brier"], 0)
        self.assertEqual(r["return_accuracy"], 1)

    def test_injective(self):
        h = paths(self.x, self.v, self.theta, 6)
        self.assertTrue((h.sort(-1).values == torch.arange(N)).all())

    def test_hidden_value(self):
        y = self.x.clone()
        y[~self.v] = 200
        torch.testing.assert_close(
            paths(y, self.v, self.theta, 5), paths(self.x, self.v, self.theta, 5)
        )

    def test_missing(self):
        st = initial(self.x[:, 0])
        last, v, dt = update(
            *st, self.x[:, 1], torch.zeros_like(self.v[:, 1]), self.ids[:, 1]
        )
        torch.testing.assert_close(last, st[0])
        torch.testing.assert_close(v, st[1])
        torch.testing.assert_close(dt, st[2] + 1)

    def test_exchangeable_padding(self):
        s = torch.ones(2, N, N)
        m = torch.zeros(2, N, dtype=torch.bool)
        torch.testing.assert_close(balance(s, m).exp(), s / N)

    def test_causality(self):
        z = self.x.clone()
        z[:, 10:] = 17
        q = self.theta.clone()
        q[-1] = 0
        torch.testing.assert_close(
            paths(self.x, self.v, q, 4)[:, :10], paths(z, self.v, q, 4)[:, :10]
        )
