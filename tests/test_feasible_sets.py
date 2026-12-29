import unittest, math, itertools, random
import numpy as np
from sbulm.feasible_sets import init, menu, change, update, sample


class Feasible(unittest.TestCase):
    def setUp(self):
        self.z = np.array(
            [
                [-np.inf, 0.0, 0.5, 0.9, 0.0],
                [-np.inf, -np.inf, 0.3, 0.2, 0.0],
                [-np.inf, -np.inf, -np.inf, 0.4, 0.0],
                [-np.inf] * 4 + [0.0],
            ]
        )
        self.weights = [0.2, 1.3, 2.0, 0.6]

    def test_flux(self):
        z = self.z
        for seq in itertools.product(range(5), repeat=4):
            real = [x for x in seq if x < 4]
            if len(set(real)) != len(real) or not np.isfinite(z[range(4), seq]).all():
                continue
            s, _, table, edges = init(z, np.array(seq))
            for e in edges:
                e.append((4, 1.0))
            own = [s.index(j) if j in s else -1 for j in range(4)]
            for i, x in enumerate(seq):
                actions, Z = menu(i, s, own, table, edges, self.weights)
                prev = 0
                for c, y, j in actions:
                    mass = c - prev
                    prev = c
                    change(s, own, i, y, j)
                    self.assertEqual(
                        own, [s.index(k) if k in s else -1 for k in range(4)]
                    )
                    rev, R = menu(i, s, own, table, edges, self.weights)
                    idx = next(
                        k for k, (_, a, b) in enumerate(rev) if a == x and b == j
                    )
                    back = rev[idx][0] - (rev[idx - 1][0] if idx else 0)
                    self.assertAlmostEqual(
                        math.exp(sum(z[range(4), seq])) * mass / Z * min(1, Z / R),
                        math.exp(sum(z[range(4), s])) * back / R * min(1, R / Z),
                        places=11,
                    )
                    change(s, own, i, x, j)
                    self.assertEqual(s, list(seq))

    def test_no_candidates(self):
        z = np.full((2, 3), -np.inf)
        z[:, -1] = 0
        p, _ = sample(z, np.array([2, 2]), (0.5, 0, False), None, 10)
        np.testing.assert_equal(p[:, -1], 1.0)

    def test_stop_option(self):
        p, _ = sample(self.z, np.full(4, 4), (0.5, 0, False), None, 10)
        self.assertTrue(np.all(p[:, -1] > 0))
        self.assertTrue(np.all(p[:3, -1] < 1.0))
