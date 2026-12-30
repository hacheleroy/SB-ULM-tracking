import itertools
import unittest
import numpy as np
import torch
from sbulm.latent_coherence import (
    H,
    S,
    integrate,
    duration_law,
    draw,
    smooth,
    inputs,
    Joint,
    ap,
)


class LatentTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(850)
        self.pot = torch.rand(1, 1, 2, 2, H, 2, generator=gen, dtype=torch.double) - 0.5
        self.init = torch.tensor([[[[[0.65, 0.35]]]]], dtype=torch.double)
        self.trans = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.double)
        self.stop = duration_law(
            torch.tensor([[3, 7]]), torch.tensor(0.25, dtype=torch.double)
        )[:, None, :, None, :].double()
        self.law = (self.pot, self.init, self.trans, self.stop)

    def test_exact_enumeration(self):
        e, _ = integrate(*self.law)
        occ = smooth(self.law)
        for j in [0, 1]:
            z = 0.0
            ref = np.zeros((2, H, 2))
            for k in range(2):
                for d in range(1, H + 1):
                    for c in itertools.product(range(2), repeat=d):
                        p = (
                            self.stop[0, 0, j, 0, d - 1].item()
                            * self.init[0, 0, 0, 0, c[0]].item()
                            / 2
                        )
                        for h, a in enumerate(c):
                            p *= np.exp(self.pot[0, 0, j, k, h, a].item())
                            if h:
                                p *= self.trans[c[h - 1], a].item()
                        z += p
                        ref[k, np.arange(d), c] += p
            self.assertAlmostEqual(e[0, 0, j].exp().item(), z, places=10)
            np.testing.assert_allclose(occ[0, 0, j], ref / z, atol=1e-10)

    def test_backward_sampling(self):
        b = 16000
        scores = torch.tensor([[[0.4, 0.15, -0.3]]]).double().expand(b, -1, -1)
        law = tuple(a if a.ndim == 2 else a.expand(b, *a.shape[1:]) for a in self.law)
        loc = np.ones((b, 1, 2, 2, H, 2))
        loc[:, :, :, 0] = 0
        y, d, c, x = draw(scores, law, loc, np.random.default_rng(42))
        np.testing.assert_array_equal(np.isfinite(x[..., 0]), c != -1)
        self.assertTrue((d[y == 0] == 3).all() and (d[y == 2] == 0).all())
        ref = smooth(self.law)[0, 0]
        for j in range(2):
            for k in range(2):
                for a in range(2):
                    p = ((c[y == j] == a) & (x[..., 0][y == j] == k)).mean(0)
                    np.testing.assert_allclose(p, ref[j, k, :, a], atol=0.025)

    def test_geometry_and_symmetry(self):
        rng = np.random.default_rng(4)
        x, v, r = rng.normal(size=(3, 2, 3, 2))
        t = np.array([[2, 3, 6], [4, 2, 5]])
        z = np.exp(1j * rng.normal(size=(2, 3, 4)))
        field = rng.normal(size=(2, H, 25, 25)) + 1j * rng.normal(size=(2, H, 25, 25))
        model = Joint()

        def infer(j, phase):
            batch, loc = inputs((x, v, t[:, j], r[:, j], phase * z, phase * field))
            pred, law, e = model.scores(batch)
            return loc, pred["joint"].detach().numpy()

        loc, a = infer(np.arange(3), 1)
        j = np.array([2, 0, 1])
        _, b = infer(j, 1j)
        np.testing.assert_allclose(b, a[:, :, [*j, 3, 4]], atol=2e-6)
        for i, k in itertools.product(range(2), range(3)):
            np.testing.assert_allclose(
                loc[i, :, k, :, t[i, k] - 1] - r[i, k], 0, atol=1e-10
            )
        np.testing.assert_allclose(loc.mean(3), loc[:, :, :, 0], atol=1e-10)

    def test_conditional_recalibration(self):
        from sbulm.latent_coherence import duration_probs, correct

        score = torch.tensor([[[0.4, 0.15, -0.3]]]).double()
        prior = [0.4] + [0.1] * 6
        for beta in [0.0, 1.0]:
            a, law = correct(score, self.law, (prior, beta))
            p = duration_probs(a, law)[0, 0].numpy()
            expected = duration_probs(score, self.law)[0, 0].numpy() if beta else prior
            np.testing.assert_allclose(p, expected, atol=1e-7)
            np.testing.assert_allclose(
                ap.marginal(a)[:, :, 0], ap.marginal(score)[:, :, 0]
            )
