import unittest, itertools
import numpy as np
from sbulm.rao_tails import sparse, conditional, variance


class Rao(unittest.TestCase):
    def setUp(self):
        self.z = np.array(
            [
                [-np.inf, 0.4, 0.5, 0.8, 0.0],
                [-np.inf, -np.inf, 0.6, 1.3, 0.0],
                [-np.inf, -np.inf, -np.inf, 1.0, 0.0],
                [-np.inf] * 4 + [0.0],
            ]
        )

    def test_expectation(self):
        z = self.z
        edges = sparse(z)
        a, b, w = [], [], []
        for seq in itertools.product(range(5), repeat=4):
            real = [x for x in seq if x < 4]
            energy = z[range(4), seq].sum()
            if len(set(real)) != len(real) or not np.isfinite(energy):
                continue
            u = np.zeros_like(z)
            u[edges[0], edges[1]] = conditional(edges, np.array(seq))
            np.testing.assert_allclose(u.sum(1), 1)
            a.append(np.eye(5)[list(seq)])
            b.append(u)
            w.append(np.exp(energy))
        avg = lambda x: np.average(x, axis=0, weights=w)
        np.testing.assert_allclose(avg(a), avg(b), atol=1.0e-12)
        self.assertTrue(np.all(avg(np.square(b)) <= avg(np.square(a)) + 1.0e-12))
        self.assertLess(avg(np.square(b)).sum(), avg(np.square(a)).sum())

    def test_occupied(self):
        z = self.z
        e = sparse(z)
        v = np.zeros_like(z)
        v[e[0], e[1]] = conditional(e, np.array([1, 2, 3, 4]))
        self.assertEqual(v[0, 2], 0)
        self.assertEqual(v[0, 3], 0)
        self.assertGreater(v[0, 1], 0)
        self.assertGreater(v[0, -1], 0)

    def test_sample_variance(self):
        self.assertAlmostEqual(variance([np.eye(2), np.eye(2)[::-1]]), 1)
