import unittest
import numpy as np
from sbulm.missing_bridge import future, bridge, energy, gibbs


class Bridge(unittest.TestCase):
    def test_brownian(self):
        params = [1.0, 0.0, 0.5]
        mean, cov = bridge(params, np.zeros((2, 2)), np.array([[3.0, 0], [8.0, 1]]), 2)
        np.testing.assert_allclose(mean, [[1, 0], [2, 0]], atol=1.0e-10)
        np.testing.assert_allclose(cov, np.array([[2, 1], [1, 2]]) / 12)

    def test_integral(self):
        # Integrate the missing 2D coordinate explicitly using a fine quadrature.
        a = [1.6, -0.65, 0.3]
        left = np.zeros((2, 2, 2))
        right = np.ones_like(left) * 0.1
        e = energy(a, left, np.zeros((1, 1, 2)), right)
        _, K = future(a, 1)
        x = np.linspace(-2, 2, 500)
        u = np.column_stack([x, np.full_like(x, 0.1), np.full_like(x, 0.1)])
        val = np.exp(-0.5 * ((u @ np.linalg.inv(K)) * u).sum(1)).sum() * (x[1] - x[0])
        val /= np.sqrt(2 * np.pi * np.linalg.det(K) / np.linalg.det(K[1:, 1:]))
        self.assertAlmostEqual(-2 * np.log(val), e[0, 1, 0], places=6)

    def test_enumeration(self):
        E = np.random.default_rng(12).normal(size=(1, 2, 2, 2))
        a = np.array(
            [
                sum(np.exp(-E[0, 0, j, k] - E[0, 1, 1 - j, 1 - k]) for j in [0, 1])
                for k in [0, 1]
            ]
        )
        p = gibbs(E, 22, chains=40, burn=2, keep=500).mean(0)[0]
        np.testing.assert_allclose(p[:, 0], a / a.sum(), atol=0.015)
        np.testing.assert_allclose(p.sum(0), 1)
