import unittest
import numpy as np
from scipy.optimize import check_grad

from sbulm import adaptive_smc as a


class TestAdaptive(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(11, 5))
        theta = rng.normal(size=57)/4
        args = (x, rng.normal(size=(11, 6)), rng.normal(size=(11, 6)), rng.random((11, 6))/66)
        err = check_grad(lambda t: a.objective(t, *args)[0], lambda t: a.objective(t, *args)[1], theta)
        self.assertLess(err, 1e-6)

    def test_no_resampling_matches_independent_sampler(self):
        data = a.scenes(100, 8, .12)
        for name, w in [("Local", [1.]), ("One step", [1., 1.])]:
            idx, mass, _, _ = a.smc(data, .12, None, name, 32, 19, resample=False)
            paths, ref = a.run(data, .12, np.array(w), 32, 19, weighted=True)
            np.testing.assert_array_equal(idx, paths)
            np.testing.assert_allclose(mass, ref, atol=1e-12)

    def test_resampling(self):
        weights = np.array([[.5, 0, .25, .25], [0, 0, 0, 1]])
        parents = a.systematic(weights, np.random.default_rng(1))
        np.testing.assert_array_equal(parents, [[0, 0, 2, 3], [3, 3, 3, 3]])

    def test_gate_extremes(self):
        data = a.scenes(8200, 12, .24)
        for h, name, rate in [(0., "Neural", 1.), (10., "Local", 0.)]:
            idx, mass, frac, _ = a.smc(data, .24, np.zeros(57), "Adaptive", 64, 77, h)
            ref, w, _, _ = a.smc(data, .24, np.zeros(57), name, 64, 77)
            np.testing.assert_array_equal(idx, ref)
            np.testing.assert_allclose(mass, w)
            np.testing.assert_allclose(a.marginals(idx, mass).sum(2), 1)
            self.assertEqual(frac, rate)
