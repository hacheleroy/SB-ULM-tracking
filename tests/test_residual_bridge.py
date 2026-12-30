import unittest
import numpy as np
import torch
from sbulm import residual_bridge as rb


class ResidualBridgeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2093)
        torch.manual_seed(909)

    def z(self, *shape):
        return self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)

    def test_gaussian_swap(self):
        a = self.z(25, 12)
        c = self.z(25, 25)
        c = c @ c.conj().T + np.eye(25)
        p = np.array([0.9, 0.05, 0.11, -0.2, 0.05, 0.8])
        G = a.conj().T @ np.linalg.solve(c, a)
        for trust in [0.0, 0.5, 1.0]:
            m, K = rb.pair_gain(dict(theta=p), self.rng.normal(size=(2, 6, 2)), trust)
            dense = np.vdot(a @ m, np.linalg.solve(c + a @ K @ a.conj().T, a @ m)).real
            np.testing.assert_allclose(rb.contrast(G, m, K), dense, atol=1e-10)
            self.assertEqual(rb.bayes_error(dense, 0.0), 0.5)
            if trust == 0:
                self.assertEqual(rb.bayes_error(dense, np.pi), 0.5)
            else:
                self.assertLess(rb.bayes_error(dense, np.pi), 0.5)
            # The two signal columns coincide at every time.
            same = np.tile(a[:, :6], (1, 2))
            m, K = rb.pair_gain(dict(theta=p), np.zeros((2, 6, 2)), trust)
            self.assertAlmostEqual(
                rb.contrast(same.conj().T @ same, m, K), 0.0, places=10
            )

    def test_bright_elimination(self):
        h = np.zeros((25, 25), complex)
        h[0, 0] = 1
        C = np.broadcast_to(np.eye(10), (25, 25, 10, 10))
        z = self.z(1, 6, 25, 25)
        t = np.full((1, 8), 2)
        loc = np.zeros((1, 8, 2))
        loc[0, :, 1] = np.arange(8)
        w, br = rb.residual((C, np.ones((25, 25)) * 1e4), h, z, t, loc)
        expected = np.zeros_like(z)
        expected[0, 1, 12, 12:20] = z[0, 1, 12, 12:20] * 25 / 26
        np.testing.assert_allclose(br, expected, atol=1e-10)
        np.testing.assert_allclose(w, z - expected, atol=1e-10)

    def test_coherent_render(self):
        psf = self.z(1, 25, 25).astype("F")
        loc = self.rng.normal(size=(1, 2, 2, 3, 6, 2)).astype("f")
        g = self.z(1, 2, 2, 3, 6).astype("F")
        out = rb.render(torch.tensor(loc), torch.tensor(g), torch.tensor(psf))
        ref = np.array(
            [
                sum(
                    rb.cf.atom(psf[0], p) * v
                    for p, v in zip(loc[..., t, :].reshape(-1, 2), g[..., t].ravel())
                )
                for t in range(6)
            ]
        )
        np.testing.assert_allclose(out[0].numpy(), ref, atol=3e-5)
        g[:, 1] = -g[:, 0]
        loc[:, 1] = loc[:, 0]
        np.testing.assert_allclose(
            rb.render(torch.tensor(loc), torch.tensor(g), torch.tensor(psf)),
            0,
            atol=3e-6,
        )

    def test_marginals_samples_and_gradients(self):
        n = 4
        t = torch.randint(2, 7, (n, 8))
        b = dict(
            f=torch.randn(n, 8, 9, 5, 6, 7),
            aux=torch.randn(n, 8, 9, 7),
            base=torch.randn(n, 8, 10, dtype=torch.float64),
            loc=torch.randn(n, 8, 9, 5, 6, 2),
            duration=torch.ones(n, 8, 6) / 6,
            ref=torch.ones(n, 8, dtype=torch.complex64),
            psf=torch.randn(n, 25, 25, dtype=torch.complex64),
            bright=torch.zeros(n, 6, 25, 25, dtype=torch.complex64),
            t=t,
        )
        net = rb.Bridge()
        torch.nn.init.normal_(net.gain.weight, std=0.1)
        a, _, p, s, prob = net(b, training=True)
        np.testing.assert_allclose(p.detach(), rb.ap.marginal(b["base"]), atol=1e-8)
        self.assertLessEqual(p[:, :, :8].sum(1).max().item(), 1 + 1e-10)
        s.abs().square().mean().backward()
        self.assertGreater(net.logit.weight.grad.norm().item(), 0)
        net.zero_grad(set_to_none=True)
        net(b, "detached", True)[3].abs().square().mean().backward()
        self.assertIsNone(net.logit.weight.grad)
        self.assertIsNone(net.enc[0].weight.grad)
        self.assertIsNotNone(net.gain.weight.grad)
        y, d, pos = rb.sample(b, a, prob, self.rng)
        for row in y:
            self.assertEqual(len(set(row[row < 8])), sum(row < 8))
        np.testing.assert_equal(np.isfinite(pos[..., 0]).sum(2), d)
        self.assertTrue(np.all(d[y == 9] == 0))
