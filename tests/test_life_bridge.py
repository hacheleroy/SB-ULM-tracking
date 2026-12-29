import unittest
import torch
import numpy as np
from sbulm.life_bridge import Life, T, graph, gibbs, objective, batch


class TestLife(unittest.TestCase):
    def test_conditional(self):
        # Two sources compete for one successor. Weights 1 (none), 2 and 3.
        paths = list(
            gibbs(
                3,
                torch.tensor([0, 1]),
                torch.tensor([2, 2]),
                np.log([2.0, 3.0]),
                45,
                40000,
            )
        )
        p = np.bincount([r[2] for r in paths]) / len(paths)
        np.testing.assert_allclose(p, [2 / 6, 3 / 6, 1 / 6], atol=0.03)

    def test_blind_features(self):
        d = np.array([0, 1, 1, 3]), np.zeros((4, 2)), np.ones(4, complex), np.ones(4)
        y = torch.rand(T, 16, 16)
        a = graph(y, d, np.array([0, 0, 1, 0]))
        b = graph(y, d, np.arange(4))
        for u, v in zip(a[:-1], b[:-1]):
            torch.testing.assert_close(u, v)
        self.assertFalse(torch.equal(a[-1], b[-1]))
        model = Life()
        loss = objective(model, batch([a, b]))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_no_candidates(self):
        i = torch.tensor([], dtype=torch.long)
        for p in gibbs(3, i, i, np.array([]), 3):
            np.testing.assert_array_equal(p, np.arange(3))
