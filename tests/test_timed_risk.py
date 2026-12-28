import unittest
import torch
import numpy as np
from sbulm.timed_risk import terminal, marginal, recent, train_weights


class TimedRisk(unittest.TestCase):
    def test_all_sources_reachable(self):
        p = torch.zeros(2, 24, dtype=torch.double)
        p[:, 23] = 1.0
        self.assertTrue((terminal(p, 6, torch.Generator().manual_seed(7)) == 23).all())

    def test_bistochastic(self):
        p = marginal(torch.tensor([[[[0, 1], [1, 0], [1, 0]]]]))
        torch.testing.assert_close(p.sum(2), torch.ones_like(p.sum(2)))
        torch.testing.assert_close(p.sum(3), torch.ones_like(p.sum(3)))
        self.assertAlmostEqual(float(p[0, 0, 0, 1]), 2 / 3)

    def test_strict_budget(self):
        s = [(a, torch.tensor(a)) for a in (1, 3, 5)]
        p, k = recent(s, 3)
        self.assertEqual(k, 1)
        self.assertEqual(p.tolist(), [3, 1, 1])
        with self.assertRaises(RuntimeError):
            recent(s, 0.99)

    def test_optimum(self):
        e = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
        a, v = train_weights(e @ e.T)
        np.testing.assert_allclose(a, [0.5, 0.5, 0.0])
        self.assertAlmostEqual(v, 0.0)
