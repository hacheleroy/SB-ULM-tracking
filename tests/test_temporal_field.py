import unittest
import numpy as np
from sbulm.temporal_field import (
    H,
    L,
    fft,
    atom,
    prepare,
    design,
    collapsed,
    predict,
    precision,
    transition,
    draw_gains,
    lines,
    bridge_residual,
)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8787)
        self.psf = np.zeros((L, L), complex)
        self.psf[0, :3] = [1, 0.4j, 0.1 + 0.2j]
        delta = np.subtract.outer(np.arange(H), np.arange(H))
        self.C = (
            self.rng.uniform(0.4, 2.0, (L, L, 1, 1))
            * 0.6 ** abs(delta)
            * np.exp(0.2j * delta)
        )
        self.y = self.rng.normal(size=(1, H, L, L)) + 1j * self.rng.normal(
            size=(1, H, L, L)
        )
        self.path = self.rng.normal(size=(1, 2, H, 2))

    def test_constant_nuisance(self):
        level = self.rng.normal(size=(L, L)) + 1j * self.rng.normal(size=(L, L))
        seen = [0, 1, 3, 4, 5]
        p, v = predict(self.C, self.y[:, None, seen], seen, [2], True)
        q, _ = predict(self.C, self.y[:, None, seen] + level, seen, [2], True)
        np.testing.assert_allclose(q, p + level, atol=1e-10)
        self.assertTrue((v > 0).all())
        np.testing.assert_allclose(precision(self.C, "level").sum(-1), 0, atol=1e-10)

    def test_gram_against_direct_operator(self):
        cache = prepare(self.y, self.psf, self.C, "level")
        scale = np.arange(1, H + 1)
        z, G = design(cache, self.path, scale)
        P = precision(self.C, "level")
        A = np.stack([fft(atom(self.psf, pos)) for pos in self.path.reshape(-1, 2)])
        A = A * np.tile(scale, 2)[:, None, None]
        for j in range(H * 2):
            proj = (P[..., j % H, :] * fft(self.y[0]).transpose(1, 2, 0)).sum(-1)
            self.assertAlmostEqual(np.vdot(A[j], proj), z[0, j])
            for i in range(H * 2):
                self.assertAlmostEqual(
                    np.vdot(A[j], P[..., j % H, i % H] * A[i]), G[0, j, i]
                )

    def test_integrated_gain_density(self):
        # Independent check via the covariance of the observed Fourier coefficients.
        # With one point response, spatially white noise and a fixed position, the
        # signal lies entirely at one spatial pixel in the original coordinates.
        psf = np.zeros_like(self.psf)
        psf[0, 0] = 1
        C = np.broadcast_to(self.C[0, 0], self.C.shape)
        cache = prepare(self.y, psf, C, "colored")
        theta = np.array([1.0, 0.0, 0.3, 0.0, 0.0])
        anchor = np.array([[1j]])
        start = np.zeros((1, 1, 2))
        path = np.zeros((1, 1, H, 2))
        scale = np.linspace(0.7, 1.3, H)
        logp, mean, Q = collapsed(cache, path, scale, start, anchor, theta)
        rho = transition(np.zeros(2), theta)
        h = np.arange(H)
        B = np.tril(rho ** (h[:, None] - h[None, :]))
        R = (1 - abs(rho) ** 2) * B @ B.conj().T
        mu = rho ** (h + 1) * 1j
        z = self.y[0, :, L // 2, L // 2]
        cov = C[0, 0] + scale[:, None] * R * scale[None, :]
        residual = z - scale * mu

        def ln(y, V):
            return -np.vdot(y, np.linalg.solve(V, y)).real - np.linalg.slogdet(V)[1]

        self.assertAlmostEqual(logp[0], ln(residual, cov) - ln(z, C[0, 0]))
        np.testing.assert_allclose(
            mean[0, 0], mu + R @ (scale * np.linalg.solve(cov, residual))
        )
        a = draw_gains(np.repeat(mean, 5000, 0), np.repeat(Q, 5000, 0), self.rng)[:, 0]
        np.testing.assert_allclose(np.cov(a.T), np.linalg.inv(Q[0]), atol=0.025)

    def test_continuous_bridge_endpoint(self):
        r = self.path[:, :, 0]
        x = lines(self.path[:, :, 1], r) + bridge_residual(1, self.rng)
        np.testing.assert_allclose(x[:, :, -1], r, atol=1e-12)

    def test_no_hidden_frame_in_preprocessing(self):
        from sbulm.temporal_field import split_movie

        raw = self.rng.normal(size=(10, 10, 96)) + 1j * self.rng.normal(
            size=(10, 10, 96)
        )
        a = split_movie(raw)
        raw[:, :, 50] += 1e6j
        b = split_movie(raw)
        np.testing.assert_array_equal(
            np.delete(a, 50, axis=0), np.delete(b, 50, axis=0)
        )
        self.assertGreater(abs(a[50] - b[50]).max(), 100.0)
