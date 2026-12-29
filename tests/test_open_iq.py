import unittest
import numpy as np
from sbulm.open_iq import cover, edges, metrics, T


class Open(unittest.TestCase):
    def test_skip_and_termination(self):
        path = cover(
            4, np.array([0, 1, 1]), np.array([2, 2, 3]), np.array([6.0, 5.0, -1.0])
        )
        np.testing.assert_array_equal(path, [0, 1, 0, 3])

    def test_temporal_order(self):
        t = np.array([0, 0, 1, 3, 7])
        i, j, x = edges((t, np.zeros((5, 2)), np.ones(5, dtype=complex), np.ones(5)))
        self.assertTrue(((t[j] > t[i]) & (t[j] - t[i] <= 5)).all())

    def test_event_scores(self):
        alive = np.zeros((T, 2), bool)
        alive[3:12, 0] = True
        alive[8:21, 1] = True
        t, ids = np.where(alive)
        r = metrics((t,), ids, ids, alive)
        for k in ("birth", "death", "detection", "idf", "endpoint"):
            self.assertEqual(r[k], 1)
        split = np.where(t < 10, ids, ids + 2)
        r = metrics((t,), ids, split, alive)
        self.assertEqual(r["endpoint"], 0)
        self.assertLess(r["idf"], 1)
