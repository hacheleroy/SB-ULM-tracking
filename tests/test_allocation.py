import unittest
import numpy as np
from sbulm import allocation as a


class TestAllocation(unittest.TestCase):
    def test_exact_budget_with_ties(self):
        for k in a.BUDGET:
            mask = a.select(np.ones(96), k)
            np.testing.assert_equal(mask.reshape(3, 32).sum(1), [k]*3)
        with self.assertRaises(ValueError):
            a.select(np.ones(30), 8)

    def test_counts(self):
        for event, total in [('clean', 6), ('miss', 6), ('clutter', 18)]:
            ids = a.assignments(3, event)
            self.assertEqual(len(np.unique(ids, axis=0)), total)
            for row in ids:
                self.assertEqual(len(set(row)), 3)

    def test_no_future_leakage(self):
        for n, event in a.CASES.values():
            batch = a.simulate(32, n, event, 75)
            q, p, x, _ = a.teacher(batch, event)
            other = (*batch[:-1], batch[-1][::-1])
            q2, p2, x2, _ = a.teacher(other, event)
            np.testing.assert_allclose(x, x2)
            np.testing.assert_allclose(q, q2)
            self.assertGreater(abs(p2-p).max(), .01)
            rng = np.random.default_rng(42)
            for k, expected in [(0, q), (32, p)]:
                proposal, take = a.propose(batch, event, 'Entropy', None, k, rng)
                np.testing.assert_allclose(expected, proposal)
                self.assertEqual(take.sum(), k)

    def test_independent_frames(self):
        batch = list(a.simulate(32, 3, 'clutter', 55))
        batch[3][:] = 0
        q, p, _, _ = a.teacher(batch, 'clutter')
        np.testing.assert_allclose(q, p, atol=1e-12)

    def test_missed_track_and_clutter_symmetry(self):
        batch = list(a.simulate(32, 3, 'clutter', 31))
        batch[4][:] = 0
        q, _, _ = a.local(batch, 'clutter')
        # For a fixed missed bubble all permutations have equal scores here.
        for i in range(3):
            block = q[:, a.assignments(3, 'clutter')[:, i] == -1]
            np.testing.assert_allclose(block.std(1), 0, atol=1e-12)
