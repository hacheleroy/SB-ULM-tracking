import tempfile
import unittest
import numpy as np
from sbulm import hybrid_bridge as hb


class HybridTests(unittest.TestCase):
    def test_covers(self):
        rng = np.random.default_rng(591)
        logits = rng.normal(size=(2, 8, 10))
        duration = np.zeros((2, 8, 6))
        duration[:, :, 3] = 1
        samples = hb.draw_covers(logits, duration, 24000, rng)
        self.assertEqual(set(samples[samples > 8]), {12})
        keys = hb.index_array(samples)
        marginal = hb.aggregate(keys, np.full((2, 24000), 1 / 24000))
        np.testing.assert_allclose(marginal, hb.ap.marginal(logits), atol=0.015)
        self.assertTrue((marginal[:, :, :8].sum(1) <= 1 + 1e-10).all())
        s = np.sort(samples, axis=-1)
        self.assertFalse(((s[:, :, 1:] == s[:, :, :-1]) & (s[:, :, 1:] < 8)).any())

    def test_endpoints(self):
        rng = np.random.default_rng(161)
        x, v, r = rng.normal(size=(3, 2, 8, 2))
        t = rng.integers(2, 7, (2, 8))
        y = np.array([[0, 1, 2, 4, 6, 8, 9, 14], [14, 12, 8, 7, 5, 4, 3, 6]])
        q = hb.paths((x, v, t, r), y, rng.normal(size=(2, 8, 6, 2)))
        for b, i in np.ndindex(y.shape):
            j = y[b, i]
            d = t[b, j] if j < 8 else j - 8
            if j < 8:
                np.testing.assert_allclose(q[b, i, d - 1], r[b, j])
            self.assertTrue(np.isfinite(q[b, i, :d]).all())
            self.assertTrue(np.isnan(q[b, i, d:]).all())

    def test_field_scores(self):
        rng = np.random.default_rng(592)
        psf = np.zeros((25, 25), complex)
        psf[0, :3] = [1, 0.3j, 0.2]
        iq = rng.normal(size=(1, 6, 25, 25)) + 1j * rng.normal(size=(1, 6, 25, 25))
        cache = hb.mb.tf.prepare(
            iq, psf, np.broadcast_to(np.eye(6), (25, 25, 6, 6)), "demeaned"
        )
        theta = np.array([0.78, 0.11, 0.015, -0.17, -0.04, 0.82])
        args = (
            *rng.normal(size=(3, 1, 8, 2)),
            rng.integers(2, 7, (1, 8)),
            theta,
            rng.uniform(0.4, 0.9, (1, 8, 1)),
            np.ones((1, 8), complex),
            *cache,
            np.zeros((1, 8, 15)),
        )
        y = np.full((4, 8), 8)
        y[1, 2] = y[3, 2] = 0
        y[2, 3] = y[3, 3] = 13
        e = np.repeat(rng.normal(size=(1, 8, 6, 2)), 4, axis=0)
        with tempfile.TemporaryDirectory() as f:
            fn = hb.compile_scores(f)
            sampler = hb.mb.compile_sampler(f)
            z = hb.field_scores(fn, args, 0, y, e)
            target = np.array(
                [hb.mb.run(sampler, args, 0, 1, 1, inspect=(a, e[0]))[-1][0] for a in y]
            )
            np.testing.assert_allclose(z[:, 0], target - target[0], atol=1.0e-10)
            np.testing.assert_allclose(z[:3, 0], z[:3, 1], atol=1.0e-10)
            self.assertAlmostEqual(z[3, 1], z[1, 0] + z[2, 0])
            self.assertGreater(abs(z[3, 1] - z[3, 0]), 1e-6)
            y[3, 3] = 0
            with self.assertRaises(ValueError):
                hb.field_scores(fn, args, 0, y, e)

    def test_no_update(self):
        rng = np.random.default_rng(584)
        x = rng.normal(size=(3, 8, 10, 4))
        data = dict(
            design=x,
            params=[1.0, 1.0, 0.0, 0.0],
            t=np.full((3, 8), 3),
            scores=rng.normal(size=(3, 12, 2)),
            labels=np.full((3, 12, 8), 8),
        )
        p, ess = hb.predict(data, dict(beta=[0.0, 0.0, 0.0], mix=0.0))
        np.testing.assert_allclose(p, hb.local(data, True))
        np.testing.assert_allclose(ess, 12)
