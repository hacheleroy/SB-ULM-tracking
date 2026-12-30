"""Numerical checks for proposal support, coherent thinning and IQ controls."""

import unittest
import numpy as np
from scipy.optimize import check_grad
from sbulm import (
    propose_links as pl,
    track_persistence as tp,
    moving_echo as me,
    elevational_exit as ee,
)


class RegimeTests(unittest.TestCase):
    def example(self):
        g = dict(
            time=np.array([0, 0, 1, 1, 2, 2]),
            i=np.array([0, 1, 2, 3]),
            j=np.array([2, 3, 4, 5]),
            x=np.random.default_rng(12).normal(size=(4, 19)),
        )
        return g, np.array([2, 3, 4, 5, -1, -1])

    def test_pool_and_budget(self):
        g, q = self.example()
        g.update(physical=q, revision=q)
        frames = [
            np.array([[0.0, 0.0, 2.0, 0.7], [1.0, 0.0, 2.0, 0.8]]) for _ in range(3)
        ]
        z = pl.pool(g, frames, 1.0)
        self.assertEqual(z.old.sum(), 4)
        self.assertEqual(len(z.i), len(set(zip(z.i, z.j))))
        self.assertTrue(np.all((z.lag >= 1) & (z.lag <= 4)))
        score = pl.probabilities(z, np.zeros(z.x.shape[1]))
        self.assertTrue(np.all((score > 0) & (score < 1)))
        for seed in range(3):
            idx = pl.choose(np.log(score), 4, np.random.default_rng(seed))
            self.assertEqual(len(set(idx)), 4)
        with self.assertRaises(ValueError):
            pl.choose(score, len(score) + 1)

    def test_marginal_and_draws(self):
        g, q = self.example()
        d = tp.decompose(g, q)
        eta = np.zeros(len(q))
        lock = np.full(len(q), 0.6)
        a, b = np.array([0, 1]), np.array([4, 5])
        p = tp.marginal(d, a, b, tp.product(d, eta), lock)
        np.testing.assert_allclose(p, 0.7)
        rng = np.random.default_rng(41)
        z = np.stack([tp.draw(q, d, eta, lock, rng) for _ in range(6000)])
        np.testing.assert_allclose(
            ((z[:, :2] >= 0) & (z[:, 2:4] >= 0)).mean(0), p, atol=0.02
        )
        with self.assertRaises(ValueError):
            tp.marginal(d, a, b[::-1], tp.product(d, eta), lock)

    def test_multi_lag_gradient(self):
        g, q = self.example()
        d, y = tp.pairs(g, q, [np.array([0, 1]), np.array([0, 1]), np.array([1, 0])])
        x = np.linspace(-0.25, 0.2, 19)
        fun = lambda w: tp.objective(w, d, "track", y)
        self.assertLess(check_grad(lambda w: fun(w)[0], lambda w: fun(w)[1], x), 2e-6)

    def test_invalid_cover(self):
        g, q = self.example()
        q[1] = 2
        with self.assertRaises(ValueError):
            tp.decompose(g, q)

    def echo(self):
        rng = np.random.default_rng(41)
        bg = rng.normal(size=(4, 9, 17, 17)) + 1j * rng.normal(size=(4, 9, 17, 17))
        psf = np.zeros((9, 9), complex)
        psf[4, 4] = 1
        return bg, psf, rng

    def test_paired_events(self):
        bg, psf, rng = self.echo()
        a, b, c, d = me.counterfactuals(bg, psf, rng)
        for alt in (b, c, d):
            np.testing.assert_array_equal(a[:, :4], alt[:, :4])
        np.testing.assert_allclose(abs(b - bg), abs(c - bg), atol=1e-12)
        np.testing.assert_allclose(a[:, 4:], bg[:, 4:])

    def test_rotation_and_future_frame(self):
        bg, _, rng = self.echo()
        f = me.signal_features(bg[:, :8])
        g = me.signal_features(bg[:, :8] * np.exp(1j * rng.normal(size=(4, 8, 1, 1))))
        np.testing.assert_allclose(f["magnitude"], g["magnitude"], atol=1e-12)
        h = me.signal_features(bg[:, :8] * np.exp(0.77j))
        np.testing.assert_allclose(f["motion"], h["motion"], atol=1e-12)
        with self.assertRaises(ValueError):
            me.signal_features(bg)

    def test_nonidentifiability(self):
        bg, psf, rng = self.echo()
        a, b, c = ee.pair(bg, psf, rng)
        np.testing.assert_array_equal(a[:, :4], b[:, :4])
        np.testing.assert_allclose(b, c, atol=1e-12)
        self.assertGreater(np.linalg.norm(a - b), 0.1)


if __name__ == "__main__":
    unittest.main()
