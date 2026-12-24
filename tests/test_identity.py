import unittest
import numpy as np
from sbulm.identity import blinded, evidence, scenes, sample, compare


class IdentityTests(unittest.TestCase):
    def test_ambiguity(self):
        p = np.zeros((10, 2, 11, 2))
        p[:, 0, :, 0] = -2
        p[:, 1, :, 0] = 2
        a, b, s = blinded(p, 78)
        np.testing.assert_array_equal(evidence(a, b)[:, 0] > 0, s == 0)
        np.testing.assert_allclose(evidence(a, b), -evidence(a, b[:, ::-1]))
        p[:, :, 4:7] = np.nan
        c, d, _ = blinded(p, 78)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)

    def test_relax(self):
        obs = scenes(472100, 1, 0.12)[0]
        a = sample(obs, 0.12, 0, 9, 100)
        self.assertTrue(np.all((a >= 0) & (a < 1296)))
        np.testing.assert_array_equal(a, sample(obs, 0.12, 1.0e-10, 9, 100))

    def test_mass(self):
        np.testing.assert_allclose(
            compare(np.array([0.6, 0.4]), np.array([0, 0])), [0.4, 0.4, 0.4]
        )
