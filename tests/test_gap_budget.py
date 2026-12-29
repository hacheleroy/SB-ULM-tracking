import unittest
import numpy as np
from sbulm.gap_budget import simulate, hide, complete, probs, select
from sbulm.crowd_transport import links


class Budget(unittest.TestCase):
    def test_completion(self):
        y, ids = simulate(8, 128, 560)
        mask = hide(ids, 12)
        x = complete(np.where(mask[..., None], np.nan, y))
        np.testing.assert_array_equal(x[~mask], y[~mask])
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertGreater(mask.sum(), 0)
        np.testing.assert_array_equal(ids[0], np.arange(8))

    def test_identity(self):
        y, ids = simulate(16, 12, 56)
        h = links(ids.argsort(1)[None])
        np.testing.assert_array_equal(probs(h), np.eye(16)[ids[1:]])

    def test_tradeoff(self):
        rows = [dict(methods=dict(a=dict(tv=0.1, ms=10), b=dict(tv=0.09, ms=20)))]
        self.assertEqual(select(rows, 0), "b")
        self.assertEqual(select(rows, 0.005), "a")
