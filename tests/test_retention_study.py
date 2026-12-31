import unittest
import numpy as np
from sbulm import latent_revisions as lr, retention_law as law, matrix_offset as mo


class RetentionTests(unittest.TestCase):
    def test_leave_one_block_out(self):
        a = law.moments("1")
        self.assertEqual(a.shape, (4, 4, 6))
        before = law.experiment(a)
        a[0, :, 2] *= 0.5
        self.assertEqual(before["folds"][0], law.experiment(a)["folds"][0])

    def test_first_detection_law(self):
        m = np.array([[0.5, 0.4, 0.1], [0.3, 0.6, 0.1]])
        q = lr.gap_mass(m)
        np.testing.assert_allclose(q[:4], [0, 0.6, 0.12, 0.06])
        self.assertLessEqual(q.sum(), 1)

    def test_capture_counts(self):
        live = np.ones((4, 1), bool)
        live[-1] = False
        m = lr.fit_capture([(live, np.array([[1], [0], [1], [0]], bool))])
        np.testing.assert_allclose(m, [[0.25, 0.5, 0.25], [0.4, 0.2, 0.4]])

    def test_multiple_edits_and_anchors(self):
        base = np.array([2, 3, 4, 5, 6, 7, -1, -1])
        alt = np.array([3, 2, 5, 4, 7, 6, -1, -1])
        limited = lr.restrict(alt, base, 1)
        np.testing.assert_array_equal(limited, [3, 2, -1, -1, 7, 6, -1, -1])
        samples = np.stack([[base, alt], [base, base]])
        _, v = lr.conditioned(samples, np.array([0.6, 0.4]), 0, 7)
        np.testing.assert_allclose(v, [0, 1, 0, 0])
        with self.assertRaises(ValueError):
            lr.conditioned(samples, np.array([0.6, 0.4]), 0, 1)

    def test_endpoint_trace(self):
        t = np.arange(10)
        q = np.array([[2, -1, 3, 4, 8, -1, -1, -1, 9, -1]])
        np.testing.assert_array_equal(lr.endpoints(t, q)[0, :, 0], [-1, 2, 4, 8])

    def test_exclusive_covers(self):
        t = np.repeat(np.arange(12), 3)
        rng = np.random.default_rng(17)
        q = lr.generate(
            (t, rng.uniform(0, 6, (36, 2)), np.ones(36) * 5),
            np.full((2, 3), 1 / 3),
            np.zeros(8),
            100,
        )
        for cover in q.reshape(-1, len(t)):
            js = cover[cover >= 0]
            self.assertEqual(len(js), len(set(js)))
            self.assertTrue(np.all(t[js] > t[cover >= 0]))
        np.testing.assert_array_equal(q[1], [lr.restrict(z, q[0, 0], 1) for z in q[2]])

    def test_range_preserving_offset(self):
        x = np.array([[0.02, 0.015, 0.074]])
        y = mo.offset(x, 0.002)
        self.assertGreater(y[0, 1], x[0, 1])
        np.testing.assert_allclose(np.linalg.norm(x), np.linalg.norm(y))
        np.testing.assert_allclose(mo.offset(y, -0.002), x)

    def test_common_gain_and_phase_response(self):
        z = np.ones((96, 2, 144), complex)
        z[:, 0] *= 1j
        m = np.array([True, False])
        self.assertTrue(np.all(mo.cross(z, m).imag > 0))
        a = mo.phase_score(z, m)
        b = mo.phase_score((0.2 - 0.35j) * z, m)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], atol=1e-12)
        np.testing.assert_allclose(a["complex"], 1)
        np.testing.assert_allclose(a["magnitude"], 0)
        self.assertAlmostEqual(mo.auc(a["magnitude"], a["angle"]), 1)
        self.assertAlmostEqual(mo.auc(a["angle"], a["angle"]), 0.5)
