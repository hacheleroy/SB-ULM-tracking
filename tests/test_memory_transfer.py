import unittest
import numpy as np
from sbulm import field_transport as ft, local_memory as lm, decoy_transfer as dt


class ProjectionTests(unittest.TestCase):
    def test_configurations_and_reciprocal_class(self):
        rng = np.random.default_rng(0)
        z = rng.normal(size=(5, 2, 2, 6, 4))
        w = ft.bridge(z)
        np.testing.assert_allclose(w.sum((1, 3, 4)), 0.5)
        np.testing.assert_allclose(w.sum((2, 3, 4)), 0.5)
        # The projection must be invariant to row and column potentials.
        shifted = (
            z + rng.normal(size=(5, 2, 1, 1, 1)) + rng.normal(size=(5, 1, 2, 1, 1))
        )
        np.testing.assert_allclose(w, ft.bridge(shifted))
        np.testing.assert_allclose(w[..., 0] / w[..., 1], np.exp(z[..., 0] - z[..., 1]))

    def test_joint_draw(self):
        rng = np.random.default_rng(90)
        w = np.zeros((3, 2, 2, 2, 4))
        w[:, 1, 0, 1, 2] = 1
        paths = rng.normal(size=(*w.shape, 3, 2, 2))
        perm, z = ft.sampler(w, paths, np.array([[0, 1], [1, 0]]), rng)
        np.testing.assert_array_equal(perm, np.tile([1, 0], (3, 1)))
        np.testing.assert_array_equal(z, paths[:, 1, 0, 1, 2])

    def test_marginal_gain_against_pixel_inverse(self):
        rng = np.random.default_rng(3)

        def noise(size):
            return rng.normal(size=size) + 1j * rng.normal(size=size)

        y = noise(13)
        A = noise((13, 3))
        c = noise(3)
        v = np.array([0.01, 2, 5])
        b = np.array(1.41)
        C = b * np.eye(13) + (A * v) @ A.conj().T
        d = y - A @ c
        exact = (
            np.vdot(y, y).real / b
            - np.vdot(d, np.linalg.solve(C, d)).real
            - np.linalg.slogdet(C / b)[1]
        )
        actual = ft.marginal_gain(A.conj().T @ y, A.conj().T @ A, c, v, b)
        self.assertAlmostEqual(actual, exact, places=10)

    def test_psf_coordinates(self):
        rng = np.random.default_rng(5)
        psf = rng.normal(size=(25, 25))
        x = rng.normal(size=(4, 2))
        expected = [lm.iq.rb.cf.atom(psf, z)[7:18, 7:18].ravel() for z in x]
        np.testing.assert_allclose(expected, lm.atoms(psf, x), atol=1.0e-12)

    def test_no_leakage_into_memory(self):
        rng = np.random.default_rng(20)
        c = rng.normal(size=(12, 6, 3)) + 1j * rng.normal(size=(12, 6, 3))
        scene = lm.Scene(None, c, np.ones(c.shape), None, None, None)
        x = lm.evidence(scene)
        c[:, 3:] = 500 + 5j
        np.testing.assert_array_equal(x, lm.evidence(scene))
        c *= 1j
        np.testing.assert_allclose(x, lm.evidence(scene))

    def test_decoy_fit_is_monotone(self):
        rng = np.random.default_rng(1)
        fit, _ = dt.mapping(rng.normal(size=1000), rng.normal(-2, size=800))
        val = fit(np.linspace(-20, 20, 401))
        self.assertTrue(np.isfinite(val).all())
        self.assertTrue(np.all(np.diff(val) >= -1e-10))

    def test_prior_shift(self):
        adapted, q = lm.prior_shift(np.zeros(5), np.zeros(15))
        self.assertAlmostEqual(q, 0.5)
        np.testing.assert_allclose(adapted, 0.5)
        self.assertGreater(lm.prior_shift(np.zeros(5), np.ones(50))[1], 0.5)
