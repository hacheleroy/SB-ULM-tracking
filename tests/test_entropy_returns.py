import unittest
import numpy as np
from scipy.stats import multivariate_normal
import torch
from sbulm import entropy_bridge as eb, long_returns as lr, masked_iq as iq


class EntropyTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(961)

    def test_cost(self):
        p = torch.zeros((1, 3), dtype=torch.double).log_softmax(1)
        s = torch.full_like(p, eb.SIGMA)
        m = torch.zeros((1, 3, 3, 2), dtype=torch.double)
        self.assertAlmostEqual(eb.knot_energy(p, m, s).item(), 0.0)
        m[0, 0, 1] = 1
        self.assertGreater(eb.knot_energy(p, m, s).item(), 0.0)

    def test_score(self):
        p = torch.zeros((1, 1), dtype=torch.double)
        m = torch.tensor(self.rng.normal(size=(1, 1, 3, 2)))
        y = torch.tensor(self.rng.normal(size=(1, 3, 2)))
        for v in (0.2, 0.48, 1.1):
            s = torch.full_like(p, v)
            K = eb.K - eb.PIN + eb.mg.C * v**2
            ref = -multivariate_normal.logpdf(
                (y - m[:, 0]).numpy().ravel(), cov=np.kron(K, np.eye(2))
            )
            self.assertAlmostEqual(eb.knot_score(p, m, s, y).item(), ref, places=8)

    def test_sampling(self):
        p = np.zeros(1)
        m = self.rng.normal(size=(1, 3, 2))
        s = np.array([0.25])
        x = eb.sample_knots(
            np.zeros(2), np.ones(2), (p, m, s), [0, 0.5, 1, 2, 3, 4], 30000, self.rng
        )
        np.testing.assert_allclose(
            x[:, 2:5].mean(0), m[0] + eb.S[:, None] / 4, atol=0.008
        )
        np.testing.assert_allclose(
            np.cov(x[:, 2:5, 0].T), eb.K - eb.PIN + 0.25**2 * eb.mg.C, atol=0.004
        )
        np.testing.assert_allclose(x[:, [0, -1]].var(0), eb.SD**2, atol=0.001)
        self.assertAlmostEqual(
            (x[:, 1] - 0.5 * (x[:, 0] + x[:, 2])).var(), eb.SIGMA**2 * 0.25, delta=0.002
        )

    def test_null(self):
        edge, n = lr.beliefs(np.array([0, 0]), np.array([0, 1]), np.log([2.0, 3.0]), 2)
        np.testing.assert_allclose(edge, [2 / 6, 3 / 6])
        np.testing.assert_allclose(n, [1 / 6, 1])

    def test_long(self):
        ids = [np.array([1]), np.array([-1])] + [np.array([1]) for _ in range(6)]
        gt = [np.array([[1, 0, 0]]) for _ in ids]
        q = np.array([2, -1, 3, 4, 5, 6, 7, -1])
        unknown = np.zeros((8, 3))
        unknown[0, 0] = 1.0
        d = lr.reduce_rows([lr.evaluate(np.arange(9), q, unknown, ids, gt)])
        self.assertEqual(d["tracks"], 1)
        self.assertEqual(d["edges"], 6)
        self.assertEqual(d["brier"], 0.0)
        self.assertEqual(d["gap"]["f1"], 1.0)
        self.assertEqual(d["identity"]["4"]["f1"], 1.0)

    def test_exclusive_stitch(self):
        q = np.array([1, -1, 3, -1, -1, -1])
        i = np.array([1, 3, 3])
        j = np.array([4, 4, 5])
        z = lr.stitch(q, i, j, np.array([[2.0], [3.0], [2.0]]), (np.ones(1), 0))
        np.testing.assert_array_equal(z, [1, 4, 3, 5, -1, -1])

    def test_mask_and_phase(self):
        z = self.rng.normal(size=(96, 200, 200)).astype("f") + 1j * self.rng.normal(
            size=(96, 200, 200)
        ).astype("f")
        a, y = iq.split(z, 68)
        z[[72, 82]] = 100
        b, w = iq.split(z, 68)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(torch.equal(y, w))
        model = iq.jb.covariance(z[:48])
        b = a[:3]
        x = iq.features(b, model)
        rot = np.exp(0.7j)
        u = iq.features(rot * b, model)
        np.testing.assert_allclose(u[0], x[0] * rot, atol=1.0e-5)
        np.testing.assert_allclose(u[1], x[1], atol=1.0e-5)
        np.testing.assert_array_equal(iq.peak_support(b), iq.peak_support(rot * b))

    def test_lifetime_and_exclusion(self):
        q, life = lr.sample_cover(
            np.array([0, 1]),
            np.array([2, 2]),
            np.array([200.0, 200.0]),
            np.tile([0.0, 0.0, 200.0, 0.0, 0.0], (3, 1)),
            self.rng,
        )
        self.assertEqual(sum(q == 2), 1)
        np.testing.assert_array_equal(life, np.where(q < 0, 2, -1))

    def test_end_to_end(self):
        truth = [np.array([[1, 0, 0], [2, 1, 1]]) for _ in range(5)]

        def scores():
            return {
                "model": {
                    "identity": {
                        str(h): {"correct": max(0, 5 - h), "predicted": max(0, 5 - h)}
                        for h in lr.LAGS
                    }
                }
            }

        d = lr.include_all(
            dict(lengths=[5], blocks=[scores()], summary=scores()), truth
        )
        self.assertAlmostEqual(d["summary"]["model"]["identity"]["4"]["all_f1"], 2 / 3)
