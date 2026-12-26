import unittest
from itertools import product
import numpy as np
from scipy.special import i1e, i0e, softmax
from scipy.optimize import brentq
from sbulm.long_bridge import factors, scenes, law, oracle, propagate, gap_filter, MAT
from sbulm.mouse_iq import track


class Checks(unittest.TestCase):
    def setUp(self):
        self.x, self.phase, _ = scenes(np.random.default_rng(42), 1, 5, [[0.2, -0.4]])

    def test_exact_against_all_paths(self):
        x, p = self.x, self.phase
        a, _ = factors(x, p, 1)
        q = law(a, oracle(a))
        paths = list(product(range(6), repeat=4))
        end = []
        pp = []
        weight = []
        gap = []
        k = brentq(lambda z: i1e(z) / i0e(z) - (i1e(2) / i0e(2)) ** 3, 0, 10)
        for path in paths:
            seq = list(zip(range(4), (0,) + path, path))
            weight.append(sum(a[0, t, i, j] for t, i, j in seq))
            pp.append(np.prod([q[0, t, i, j] for t, i, j in seq]))
            u, v, w, z = MAT[list(path)]
            end.append(u @ v @ w @ z)
            gap.append(k * np.cos((v @ w @ z) @ p[0, 4] - p[0, 1]).sum())
        np.testing.assert_allclose(softmax(weight), pp, atol=1e-12)
        e = np.einsum("n,nij->ij", softmax(weight), end)
        np.testing.assert_allclose(propagate(q)[1][0], e, atol=1e-12)
        g = np.einsum("n,nij->ij", softmax(np.add(weight, gap)), end)
        np.testing.assert_allclose(
            gap_filter(q, p, np.array([[True, True, False, False, True]]), 2)[0],
            g,
            atol=1e-12,
        )

    def test_phase_invariance(self):
        a, _ = factors(self.x, self.phase, 4)
        b, _ = factors(self.x, self.phase + 1.6, 4)
        np.testing.assert_allclose(a, b, atol=1e-10)

    def test_no_visible_marks(self):
        a, m = factors(self.x, self.phase, 4, 50)
        b, _ = factors(self.x, self.phase, 0, 0)
        np.testing.assert_allclose(a, b)
        q = law(a, oracle(a))
        np.testing.assert_allclose(gap_filter(q, self.phase, m, 2), propagate(q)[1])

    def test_zero_movie(self):
        self.assertEqual(track(np.zeros((10, 10, 6))), [])
