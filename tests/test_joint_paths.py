import unittest, random, math
import numpy as np
from sbulm.joint_paths import menu, flip, back, loglaw, shortlist, step


class Joint(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(42).normal(size=(15, 16))
        self.w = [0.3, -0.25, 0.7, 1.3, -0.1]
        self.s = list(range(3, 15)) + [15] * 3
        self.pairs = [(0, 1), (1, 2)]

    def test_flux_with_selection(self):
        z = self.z
        z[3, 8] = -np.inf
        pi = lambda s: math.exp(sum(z[a, x] for a, x in enumerate(s)))
        s = self.s.copy()
        opts = menu(z, s, self.pairs)
        q = loglaw(opts, self.w)
        changes = []
        for i, m in enumerate(opts):
            r, j = back(z, s, self.pairs, m)
            self.assertEqual(self.s, s)
            v = loglaw(r, self.w)[j]
            t = s.copy()
            flip(t, m)
            changes.append(len(opts) != len(r))
            self.assertAlmostEqual(
                pi(s) * math.exp(q[i] + min(0, m[2] + v - q[i])),
                pi(t) * math.exp(v + min(0, r[j][2] + q[i] - v)),
                places=11,
            )
            flip(t, r[j])
            self.assertEqual(s, t)
        self.assertTrue(any(changes))

    def test_same_exits(self):
        rng = random.Random(67)
        s = self.s.copy()
        for _ in range(100):
            step(self.z, s, self.pairs, self.w, rng)
            for i in range(3):
                u = i
                for _ in range(4):
                    u = s[u]
                self.assertEqual(u, i + 12)

    def test_repeated_draw(self):
        self.assertEqual(shortlist(random.Random(5), [(1, 2)], [1.0]), ((1, 2),))
