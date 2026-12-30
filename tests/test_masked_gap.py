import unittest
import numpy as np
from sbulm import masked_gap as m
from sbulm import joint_gap as j
from sbulm import mixture_gap as b


class GapTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(95)
        self.grid = np.array([[0, 0], [1.0, 1.0]])
        self.cfg = dict(r=1.0, scale=3.0, threshold=2.0)

    def test_blind(self):
        raw = self.rng.integers(0, 255, (5, 512, 512), "u1")
        seq = (raw, None, self.grid, self.cfg, np.array([0.2, 0.5]), 1, [0])
        a = j.make(seq, 0)
        raw[2] = 0
        other = j.make(seq, 0)
        for name in ["x", "a", "b", "patch", "prior", "field", "line", "i", "j"]:
            np.testing.assert_array_equal(getattr(a, name), getattr(other, name))
        self.assertGreater(len(a.i), 0)

    def test_extra(self):
        pts = np.array([[10, 10, 2, 0.6, 0]], float)
        q = np.array([[20, 20, 2, 0.6, 0]], float)
        far = np.array([[22, 20, 2, 0.6, 0]], float)
        z = np.zeros((512, 512))
        a = j.generate(pts, q, far, z, z, self.grid, 1.0)
        np.testing.assert_allclose(a[1, [0, 1, 4]], [19, 20, 2])
        i, k = j.pairs(a, a, 1)
        g = j.Gap(a, a, i, k, None, None, None, None, 1, None, None)
        ix = m.choose(g, np.ones(len(i)))
        self.assertEqual(len(set(i[ix])), 2)
        self.assertEqual(len(set(k[ix])), 2)
        self.assertEqual(len(m.choose(g, np.ones(len(i)), 0, 3)), 1)
        self.assertEqual(len(m.choose(g, np.ones(len(i)), 3, 0)), 0)

    def test_mixture(self):
        means = np.zeros((2, 3, 2))
        means[:, 1, 0] = [-1, 1]
        p = np.log([0.5, 0.5])
        s = np.array([0.15, 0.15])
        law = (p, means, s)
        self.assertTrue(b.valley(tuple(x[None] for x in law))[0])
        paths = b.draw(
            np.zeros(2), np.zeros(2), law, [0, 1.75, 2, 2.25, 4], 3000, self.rng
        )
        np.testing.assert_allclose(paths[:, [0, -1]], 0)
        self.assertAlmostEqual((paths[:, 2, 0] > 0).mean(), 0.5, delta=0.04)
        self.assertGreater(np.mean(paths[:, 1, 0] * paths[:, 3, 0] > 0), 0.99)
        with self.assertRaises(ValueError):
            b.draw(np.zeros(2), np.zeros(2), law, [2, 1], 2, self.rng)

    def test_density(self):
        from scipy.stats import multivariate_normal

        y = self.rng.normal(size=(3, 2))
        law = (np.zeros((1, 1)), np.zeros((1, 1, 3, 2)), np.full((1, 1), 0.48))
        score = b.diagnostic(law, y[None], 1)
        self.assertAlmostEqual(
            score[0, 0],
            -multivariate_normal.logpdf(
                y.ravel(), cov=np.kron(b.C, 0.48**2 * np.eye(2))
            ),
        )
        np.testing.assert_allclose(b.diagnostic(b.anchored(law), y[None], 1), score)

    def test_renderer(self):
        a = np.array([[150, 130, 2, 0.75, 0], [180, 140, 3, 0.5, 0]])
        g = j.Gap(
            a,
            a,
            np.arange(2),
            np.arange(2),
            None,
            np.repeat(a[:, None, :2], 3, 1),
            None,
            self.grid,
            1,
            None,
            None,
        )
        law = (np.log(np.full((2, 3), 1 / 3)), np.zeros((2, 3, 3, 2)), None)
        self.assertFalse(m.render(g, law, []).any())
        img = m.render(g, law, [1])
        self.assertEqual(np.unravel_index(img.argmax(), img.shape), (70, 90))
        self.assertEqual(img[65, 75], 0)

    def test_masked_cv(self):
        grids = [(0, 0), (1, 0)]
        prefix = []
        for _ in range(24):
            x, z, noise = self.rng.normal(size=(3, 100))
            base = np.column_stack([np.ones_like(x), x, 0.7 * x + 0.2 * z])
            prefix.append([m.gram(base, v) for v in (noise, z)])
        opt, gains, risk = m.select(prefix, grids)
        self.assertEqual(opt, (1, 0))
        self.assertLess(risk[1], 1.0e-10)
        np.testing.assert_allclose(gains["masked"], [0, 0.7, -1, 0.2], atol=1.0e-6)
