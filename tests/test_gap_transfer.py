import unittest
import numpy as np
import torch
from sbulm import native_dynamics as nd, open_transport as ot, fragment_movies as fm


class PhaseTests(unittest.TestCase):
    def test_global_phase_equivariance(self):
        rng = np.random.default_rng(6)
        c = rng.normal(size=(15, 3)) + 1j * rng.normal(size=(15, 3))
        h = np.arange(15) % 7 + 1
        for key in ["hold", "drift", "full"]:
            w = rng.normal(size=(nd.design(c, h, key).shape[1], 2))
            mu, k = nd.forecast(c, h, w, key)
            z, l = nd.forecast(c * 1j, h, w, key)
            np.testing.assert_allclose(z, 1j * mu, atol=1e-8)
            np.testing.assert_allclose(k, l)

    def test_known_rotation(self):
        c = np.exp(1j * np.array([[0, 0.2, 0.4]]))
        for h in [1, 2, 5]:
            m, _ = nd.forecast(c, h, np.array([[3, 0], [0, 0], [0, 0]]), "drift")
            np.testing.assert_allclose(m, np.exp(1j * (0.4 + 0.2 * h)), atol=1.0e-6)


class TransportTests(unittest.TestCase):
    def test_single_link_analytic(self):
        g = (torch.tensor([0]), torch.tensor([1]), 2)
        p, a, b = ot.project(
            torch.zeros(1, dtype=torch.float64), g, steps=64, check=True
        )
        self.assertAlmostEqual(float(p[0]), (3 - np.sqrt(5)) / 2)
        self.assertEqual(float(a[1]), 1.0)
        self.assertEqual(float(b[0]), 1.0)

    def test_newton_enforces_both_marginals(self):
        i = torch.tensor([0, 0, 1, 1])
        j = torch.tensor([2, 3, 2, 3])
        s = torch.tensor([11.0, -6.0, 1.0, 12.0], dtype=torch.float64)
        p, a, b = ot.project(s, (i, j, 4))
        P = np.zeros((1, 4, 4))
        P[0, i, j] = p
        P, a, b = ot.polish(P, a.numpy()[None], b.numpy()[None])
        np.testing.assert_allclose(P.sum(2) + a, 1.0, atol=1.0e-10)
        np.testing.assert_allclose(P.sum(1) + b, 1.0, atol=1.0e-10)
        np.testing.assert_allclose(P[0, i, j] / (a[0, i] * b[0, j]), s.exp().numpy())

    def test_gradients_through_transport(self):
        g = (torch.tensor([0, 0, 1]), torch.tensor([1, 2, 2]), 3)
        s = torch.tensor([0.3, -1.0, 2.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: ot.project(x, g), (s,)))

    def test_sample_preserves_marginals_and_exclusivity(self):
        p = np.array([[0.0, 0.3, 0.5], [0.0, 0.0, 0.4], [0.0, 0.0, 0.0]])
        rng = np.random.default_rng(906)
        count = np.zeros_like(p)
        for i in range(2000):
            q = ot.draw_cover(p, rng)
            ix = np.flatnonzero(q >= 0)
            self.assertEqual(len(set(q[ix])), len(ix))
            count[ix, q[ix]] += 1
        np.testing.assert_allclose(count / 2000, p, atol=0.04)

    def test_generating_multiple_gaps(self):
        m = fm.Movie(
            np.array([0, 5, 13, 17]), np.zeros((4, 3, 2)), None, None, None, None
        )
        p = np.zeros((4, 4))
        p[0, 1] = p[1, 2] = 1
        paths = ot.trajectory_draw(m, p, np.random.default_rng(2))
        self.assertEqual([(t, len(a)) for t, a in paths], [(0, 16), (17, 3)])
        np.testing.assert_allclose(paths[0][1][m.start[:3]], 0.0)

    def test_simulator_has_no_identity_input_to_graph(self):
        psf = np.zeros((25, 25), complex)
        psf[0, 0] = 1.0
        obs, truth = fm.simulate(np.zeros((48, 25, 25)), psf, [np.ones(8)], 4, 8131)
        self.assertFalse(hasattr(obs, "ids"))
        phase = {
            key: np.ones((nd.design(np.ones((1, 3)), 2, key).shape[1], 2))
            for key in ["hold", "drift", "full"]
        }
        g = fm.graph(obs, phase)
        self.assertTrue(np.all(g["h"] >= 2))
        self.assertTrue(np.all(g["h"] <= fm.H))
        ix = truth["next"][g["i"]] == g["j"]
        self.assertEqual(ix.sum(), len(obs.start) - 4)
