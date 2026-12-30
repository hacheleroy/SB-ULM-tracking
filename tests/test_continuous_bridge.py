import unittest
import numpy as np
from sbulm import continuous_bridge as cb
from sbulm import ultra_bridge as ub


class ContinuousTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(193)

    def test_entropy_optimum(self):
        for d in (2, 4, 6):
            c = cb.coupling(d, 0.48, 0.15)
            self.assertAlmostEqual(c / (0.15**4 - c * c), 1 / (d * 0.48**2))
            self.assertTrue(0 < c < 0.15**2)

    def test_continuous_time(self):
        t = np.array([0.0, 0.25, 1.2, 2.0, 4.0])
        f = self.rng.normal(size=(3, 2))
        shift, C = cb.moments(f, t, 0.48, 0.15)
        np.testing.assert_allclose(shift[[0, -1]], 0, atol=1.0e-12)
        np.testing.assert_allclose(np.diag(C)[[0, -1]], 0.15**2)
        self.assertAlmostEqual(C[0, -1], cb.coupling(4, 0.48, 0.15))
        a, b = np.array([-1.0, 0.0]), np.array([2.0, -3.0])
        p = cb.draw(a, b, f, t, 0.48, 0.15, self.rng, 40000)
        np.testing.assert_allclose(
            p.mean(0), a + (b - a) * t[:, None] / 4 + shift, atol=0.009
        )
        np.testing.assert_allclose(np.cov(p[:, :, 0].T), C, atol=0.006)
        with self.assertRaises(ValueError):
            cb.moments(f, [-1], 0.48, 0.15)

    def test_batch_bridge(self):
        d = np.array([[2, 5, 7]])
        f = self.rng.normal(size=(1, 1, 3, 6, 2, 1))
        m = cb.design(f, d)[..., 0]
        z = cb.paths(np.zeros_like(m), d, m, self.rng, 24000)
        for j, n in enumerate([2, 5]):
            shift, C = cb.moments(
                f[0, 0, j, : n - 1, :, 0], np.arange(1, n + 1), 0.48, 0.15
            )
            np.testing.assert_allclose(z[0, 0, j, :, :n].mean(0), shift, atol=1.0e-10)
            np.testing.assert_allclose(np.cov(z[0, 0, j, :, :n, 0].T), C, atol=0.012)
        self.assertAlmostEqual(z[0, 0, 2, :, -1, 0].var(), 6 * 0.48**2, delta=0.056)

    def test_generate_exclusive_paths(self):
        n = cb.N
        a = np.zeros((1, n, 2))
        obs = (
            a,
            a,
            np.full((1, n), 4),
            a,
            np.ones((1, n, 4), complex),
            np.zeros((1, cb.H, cb.L, cb.L), complex),
        )
        logits = np.full((1, n, n + 2), -80.0)
        logits[0, np.arange(n), np.arange(n)] = 0.0
        y, p = cb.sample_returns(logits, obs, obs[-1], np.ones(10), self.rng)
        np.testing.assert_array_equal(y[0], np.arange(n))
        self.assertEqual(p[0, 0].shape, (33, 2))
        self.assertFalse(np.array_equal(p[0, 0], p[0, 1]))

    def test_threshold(self):
        p = cb.ap.marginal(self.rng.normal(size=(5, cb.N, cb.N + 2)))
        np.testing.assert_allclose(p.sum(-1), 1.0)
        self.assertLessEqual(p[:, :, : cb.N].sum(1).max(), 1 + 1.0e-10)
        a = cb.adapt(p)
        self.assertLessEqual(abs(cb.risk(p, a) - 0.1), abs(cb.risk(p, 0.31) - 0.1))
        self.assertNotIn(25, cb.other(15))
        self.assertNotIn(15, cb.other(25))

    def test_ultra(self):
        np.testing.assert_array_equal(
            ub.compose([np.array([1, -1, 0]), np.array([-1, 2])]), [2, -1, -1]
        )
        y = np.arange(2000) < 1000
        source = np.where(y, 1.0, -6.0)
        _, p, d = ub.label_shift(source, y, np.where(np.arange(1000) < 250, 1.0, -6.0))
        self.assertAlmostEqual(p, 0.25, places=2)
        self.assertLess(d, 0)
        # No gradient in a constant field, even at the borders.
        X = ub.design(
            np.ones((3, 5, 5)),
            self.rng.normal(size=(4, 3, 2)),
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            1,
        )
        np.testing.assert_allclose(X, 0, atol=1.0e-12)
