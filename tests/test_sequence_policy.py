import unittest
import numpy as np
import torch
from sbulm.sequence_policy import focus, features, fit, choose, ACTIONS, effort


class Policy(unittest.TestCase):
    def test_partial(self):
        g = torch.Generator().manual_seed(7)
        m = torch.randn((200, 16, 16), generator=g, dtype=torch.double)
        h = torch.arange(16).expand(200, -1)
        a, _ = focus(m, h, g, [0.15, 4, 6])
        torch.testing.assert_close(a.sort(1).values, h)
        self.assertTrue(((a != h).sum(1) <= 8).all())
        self.assertTrue((a != h).any())

    def test_ambiguity(self):
        y = torch.zeros((2, 4, 16, 3), dtype=torch.double)
        v = torch.ones(y.shape[:3], dtype=torch.bool)
        v[0, 1] = False
        x = features(y, v, [None, None, None, torch.ones(2)])
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[0, 1], 0.25)

    def test_cost(self):
        x = np.ones((18, 4))
        model = fit(x, np.ones((18, len(ACTIONS))))
        np.testing.assert_array_equal(
            choose(model, x), np.full(18, effort(ACTIONS).argmin())
        )

    def test_decision(self):
        x = np.ones((18, 4))
        x[:9, 0] = -1
        y = np.ones((18, len(ACTIONS)))
        y[:9, 0] = 0
        y[9:, 1] = 0
        model = fit(x, y)
        np.testing.assert_array_equal(choose(model, x), [0] * 9 + [1] * 9)
