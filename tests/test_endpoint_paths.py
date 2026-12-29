import random, unittest
import numpy as np
from sbulm.endpoint_paths import routes, law, bridge


class Paths(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(42).normal(size=(10, 11))
        self.w = [0.5, 1.3, 1.6, 0.8]
        self.path = list(range(2, 10)) + [10, 10]

    def test_detailed_balance(self):
        def moves(s):
            links, g, m = routes(self.z, s, 0, 1)
            p, a = law(g, m, self.w)
            result = {}
            for mask, q, accept in zip(m, p, a):
                v = list(s)
                for i in mask:
                    u, t = links[i]
                    v[u], v[t] = v[t], v[u]
                result[tuple(v)] = q * accept
            return result

        pi = lambda s: np.exp(sum(self.z[i, x] for i, x in enumerate(s)))
        s = tuple(self.path)
        self.assertEqual(len(moves(s)), 7)
        for t, q in moves(s).items():
            self.assertAlmostEqual(pi(s) * q, pi(t) * moves(t)[s], places=10)

    def test_endpoints(self):
        rng = random.Random(12)
        s = self.path.copy()
        changed = 0
        for _ in range(120):
            changed += bridge(self.z, s, 0, 1, self.w, rng)[1]
            for a in range(2):
                v = a
                for _ in range(4):
                    v = s[v]
                self.assertEqual(v, a + 8)
        self.assertGreater(changed, 0)

    def test_impossible(self):
        s = self.path
        self.assertIsNone(routes(self.z, s, 0, 2))
        self.assertIsNone(routes(self.z, s, 2, 3))
        self.z[[0, 2, 4], [3, 5, 7]] = -np.inf
        self.assertIsNone(routes(self.z, s, 0, 1))
