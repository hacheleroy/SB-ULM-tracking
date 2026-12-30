import tempfile
import unittest
import numpy as np
from sbulm import moving_bridge as mb
from sbulm.temporal_field import atom, fft, precision, prepare


def dense(s, noise, theta, trust, t, x, v, r, anchor, psf, field, C, mode, prior):
    # Independent reference, whitening columns explicitly rather than
    # table lookups. Integrate gains via their covariance, not precision.
    slots = []
    means = []
    covs = []
    for i, j in enumerate(s):
        d = t[j] if j < 8 else j - 8
        if d == 0:
            continue
        pos = 0.48 * noise[i, :d].cumsum(0)
        slope = (r[j] - x[i] - pos[-1]) / d if j < 8 else v[i]
        pos += x[i] + np.arange(1, d + 1)[:, None] * slope
        dx = np.diff(pos, axis=0, prepend=x[i : i + 1])
        rho = theta[0] * np.exp(
            -theta[1] * (dx**2).sum(1) + 1j * (theta[2] + dx @ theta[3:5])
        )
        rho *= np.r_[trust[i], np.full(d - 1, theta[5])]
        means.extend(anchor[i] * np.cumprod(rho))
        B = np.linalg.inv(np.eye(d) - np.diag(rho[1:], -1))
        covs.append((B * (1 - abs(rho) ** 2)) @ B.conj().T)
        slots.extend(
            (h, a, 5.0 if j < 8 and h == d - 1 else 1.3) for h, a in enumerate(pos)
        )
    for j in range(8):
        if j not in s:
            slots.append((t[j] - 1, r[j], 5.0))
            means.append(0.0)
            covs.append(np.eye(1))
    from scipy.linalg import block_diag

    cov = block_diag(*covs)
    mu = np.array(means)
    P = precision(C, mode)
    A = np.zeros((len(mu), 6, 25, 25), complex)
    for i, (h, z, mag) in enumerate(slots):
        A[i, h] = fft(mag * atom(psf, z))
    W = np.einsum("xyij,bjxy->bixy", P, A).reshape(len(mu), -1)
    A = A.reshape(len(mu), -1)
    z = fft(field).ravel()
    G = W.conj() @ A.T
    b = W.conj() @ (z - mu @ A)
    post = np.linalg.solve(G + np.linalg.inv(cov), b)
    score = (
        prior[np.arange(8), s].sum()
        + 2 * np.vdot(mu, W.conj() @ z).real
        - np.vdot(mu, G @ mu).real
    )
    score += np.vdot(b, post).real - np.linalg.slogdet(np.eye(len(mu)) + cov @ G)[1]
    return score, mu + post


class MovingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.fn = mb.compile_sampler(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_dense(self):
        rng = np.random.default_rng(42)
        psf = np.zeros((25, 25), complex)
        psf[0, :3] = [1, 0.4j, 0.1 + 0.2j]
        delta = np.subtract.outer(np.arange(6), np.arange(6))
        C = (
            rng.uniform(0.4, 2.0, (25, 25, 1, 1))
            * 0.6 ** abs(delta)
            * np.exp(0.2j * delta)
        )
        iq = rng.normal(size=(1, 6, 25, 25)) + 1j * rng.normal(size=(1, 6, 25, 25))
        t = np.array([2, 4, 5, 4, 6, 3, 6, 5])
        x, v, r = rng.normal(size=(3, 8, 2))
        anchor = np.exp(1j * np.arange(8))
        theta = np.array([0.951, 0.11, 0.015, -0.17, -0.04, 0.82])
        trust = rng.uniform(0.25, 0.95, 8)
        prior = mb.option_prior(x[None], v[None], t[None], r[None], 0.21)
        s = np.array([0, 5, 3, 8, 9, 10, 14, 2])
        e = rng.normal(size=(8, 6, 2))
        for mode in ["demeaned", "level"]:
            cache = prepare(iq, psf, C, mode)
            args = (
                x[None],
                v[None],
                r[None],
                t[None],
                theta,
                trust[:, None],
                anchor,
                *cache,
                prior,
            )
            ref, mu = dense(
                s, e, theta, trust, t, x, v, r, anchor, psf, iq[0], C, mode, prior[0]
            )
            result = mb.run(self.fn, args, 0, 1, 1, inspect=(s, e))
            self.assertAlmostEqual(result[-1][0], ref, places=7)
            np.testing.assert_allclose(result[-2][0, : len(mu)], mu, atol=1.0e-9)
            shifts = rng.normal(size=(1, 8, 15, 12)) * 0.18
            center = shifts[0, np.arange(8), s].reshape(e.shape)
            shifted = mb.run(
                self.fn, args, 0, 1, 1, (prior, shifts), inspect=(s, e - center)
            )
            self.assertAlmostEqual(
                shifted[-1][0], ref - (center * (e - 0.5 * center)).sum(), places=7
            )
            np.testing.assert_allclose(shifted[-2][0, : len(mu)], mu, atol=1.0e-9)
            p, _, end, path, _, _, sums = mb.run(
                self.fn, args, 4, 32, 1, (prior, shifts), moments=True
            )
            np.testing.assert_allclose(p.sum(-1), 1)
            self.assertTrue((p[:, :, :8].sum(1) <= 1).all())
            self.assertTrue((sums[p == 0] == 0).all())
            for i, j in enumerate(end[0]):
                d = t[j] if j < 8 else j - 8
                self.assertTrue(np.isnan(path[0, i, d:]).all())
                self.assertTrue(np.isfinite(path[0, i, :d]).all())
                if j < 8:
                    np.testing.assert_equal(path[0, i, d - 1], r[j])

    def test_motion(self):
        rng = np.random.default_rng(411)
        fixed = np.repeat(rng.normal(size=(2, 1, 25, 25)), 6, axis=1)
        np.testing.assert_allclose(mb.motion_features(fixed)[:, 1:], 0)
        movie = rng.normal(size=(96, 200, 200))
        base, pred = mb.conditional_kernel(movie)
        C = mb.cov_batch(base, pred["motion"], np.arange(2))
        np.testing.assert_allclose(C, C.conj().swapaxes(-1, -2))
        self.assertTrue((np.linalg.eigvalsh(C) > 0).all())
        movie[48:54] *= 3
        _, other = mb.conditional_kernel(movie)
        np.testing.assert_array_equal(pred["motion"][0], other["motion"][0])
        self.assertGreater(np.linalg.norm(pred["motion"][1] - other["motion"][1]), 0)
