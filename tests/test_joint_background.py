import tempfile
import unittest
import numpy as np
from scipy.special import softmax
from sbulm import joint_background as jb


class JointBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(771)

    def z(self, *shape):
        return self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)

    def test_masked_prediction(self):
        a = self.z(10, 10)
        c = a @ a.conj().T + np.eye(10)
        C = np.broadcast_to(c, (25, 25, 10, 10))
        P, W = jb.operators(C, True)
        full = np.linalg.inv(c)
        # Precision identity from completing the square in the missing component.
        np.testing.assert_allclose(W[0, 0], -np.delete(full[4], 4) / full[4, 4])
        observed = self.z(2, 9, 25, 25)
        signal = self.z(2, 6, 25, 25)
        _, predict = jb.background_prediction(W, observed, signal)
        residual = observed.copy()
        residual[:, 4:] -= signal[:, 1:]
        direct = signal[:, 0] + np.einsum("i,bixy->bxy", W[0, 0], residual)
        np.testing.assert_allclose(predict, direct, atol=1e-11)
        h = np.zeros((25, 25))
        h[0, 0] = 1
        score, gram = jb.cache(P, observed, h, True)
        np.testing.assert_equal(score[:, 0], 0)
        np.testing.assert_equal(gram[0], 0)
        np.testing.assert_equal(gram[:, 0], 0)
        expected = np.einsum("ij,bjxy->bixy", P[0, 0, 4:], observed)
        np.testing.assert_allclose(score[:, 1:], expected, atol=1e-11)

    def test_rim_and_covariance(self):
        z = self.z(2, 6, 25, 25)
        scale = jb.level(z, 1)
        z[..., 3:22, 3:22] *= 1e3
        np.testing.assert_equal(jb.level(z, 1), scale)
        model = (np.eye(10)[None, None], np.ones((1, 1)))
        for k in [0, 1, 255]:
            C = jb.augmented(model, k)
            self.assertGreater(np.linalg.eigvalsh(C).min(), 0.99)
            P, _ = jb.operators(C, False)
            np.testing.assert_allclose(P[0, 0] @ C[0, 0, 4:, 4:], np.eye(6), atol=1e-10)

    def test_weighted_images_and_evidence(self):
        x, v, r = self.rng.normal(size=(3, 1, 8, 2))
        t = np.array([[3, 2, 6, 3, 4, 5, 2, 4]])
        theta = np.array([0.81, 0.03, 0.004, 0.1, -0.1, 0.9])
        trust = self.rng.uniform(0.3, 0.8, size=(1, 8, 1))
        anchor = np.exp(1j * self.rng.normal(size=(1, 8)))
        observed = self.z(1, 6, 25, 25)
        psf = np.zeros((25, 25))
        psf[0, 0] = 1
        data, gram = jb.cache(
            np.broadcast_to(np.eye(6), (25, 25, 6, 6)), observed, psf, False
        )
        args = x, v, r, t, theta, trust, anchor, data, gram, np.zeros((1, 8, 15))
        y = np.array([[0, 1, 9, 10, 14, 8, 8, 8], [8] * 8, [4, 5, 3, 1, 0, 6, 2, 7]])
        e = self.rng.normal(size=(3, 8, 6, 2))
        ratio = np.array([-1.0, 0.1, 1.0])
        with tempfile.TemporaryDirectory() as d:
            fn = jb.compile_kernel(d)
            ref = jb.mb.compile_sampler(d)
            ll, maps = jb.decode(fn, args, 0, y, e, ratio)
            expected = np.zeros_like(maps)
            for i, w in enumerate(softmax(ll)):
                labels = y[i : i + 1]
                eps = e[i : i + 1]
                result = jb.mb.run(ref, args, 0, 1, 1, inspect=(labels, eps))
                self.assertAlmostEqual(ll[i], result[-1][0] + ratio[i])
                gains = result[-2][0]
                paths = jb.hb.paths((x, v, t, r), labels, eps)[0]
                m = 0
                for j, a in enumerate(y[i]):
                    duration = t[0, a] if a < 8 else a - 8
                    for h in range(duration):
                        b = 5 if a < 8 and h == duration - 1 else 1.3
                        expected[h] += w * gains[m] * b * jb.cf.atom(psf, paths[j, h])
                        m += 1
                for j in range(8):
                    if j not in y[i]:
                        expected[t[0, j] - 1] += (
                            w * gains[m] * 5 * jb.cf.atom(psf, r[0, j])
                        )
                        m += 1
            np.testing.assert_allclose(maps, expected, atol=1e-10)
            y[0, 0] = 1
            with self.assertRaises(ValueError):
                jb.decode(fn, args, 0, y, e, ratio)

    def test_zero_component(self):
        z = self.z(2, 9, 25, 25)
        w = self.z(25, 25, 9)
        base, joint = jb.background_prediction(w, z, np.zeros((2, 6, 25, 25)))
        np.testing.assert_equal(base, joint)

    def test_mixture_recovers_known_prior(self):
        from unittest.mock import patch

        rng = self.rng
        x, v, r = (
            rng.normal(size=(1, 8, 2)),
            rng.normal(size=(1, 8, 2)),
            rng.normal(size=(1, 8, 2)),
        )
        t = rng.integers(2, 7, size=(1, 8))
        obs = (x, v, t, r, np.ones((1, 8, 4)), self.z(1, 6, 25, 25))
        geo = jb.ap.geometry(*obs[:4])
        fake = (geo + rng.normal(size=geo.shape))[..., None]
        dur = np.full((1, 8, 6), 1 / 6)
        with patch.object(jb.hb, "features", return_value=(fake, dur)), patch.object(
            jb.sg, "frozen", return_value={"params": [1.0]}
        ):
            y, lr, _ = jb.proposals(obs, {}, np.ones(1), 24000, 22, False)
        self.assertLessEqual(lr.max(), np.log(2.0))
        self.assertAlmostEqual(np.exp(lr).mean(), 1.0, delta=0.014)
        p, _ = jb.pr.summaries(y, lr)
        np.testing.assert_allclose(p, jb.ap.marginal(geo), atol=0.018)
