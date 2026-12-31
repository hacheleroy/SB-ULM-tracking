import unittest, tempfile, shutil
import numpy as np
import torch
from sbulm import (
    rate_prior as rp,
    crowd_fit as cf,
    rate_transfer as rt,
    rate_native as rn,
)
from sbulm.rate_sampler import sample, build, bind
from sbulm.expanded_generator import inject as original
from sbulm.expanded_study import independent
from sbulm.rate_study import score


class RateTests(unittest.TestCase):
    def test_density(self):
        p = torch.tensor(
            [[0.2, 0.15, 0.12, 0.07, 0.2, 0.07, 0.1, 0.09]], dtype=torch.float64
        )
        z = torch.linspace(-0.21, 0.21, 12001, dtype=torch.float64)
        z[6000] = 1e-15
        f = torch.stack([(-rp.density_loss(p.log(), a[None])).exp() for a in z[::100]])
        self.assertAlmostEqual(float(torch.trapezoid(f, z[::100])), 0.8, places=7)
        self.assertAlmostEqual(
            float(rp.density_loss(p.log(), torch.zeros(1))), -np.log(0.2)
        )
        np.testing.assert_allclose(rp.nodes(p.numpy()).sum(), 1)

    def test_signed_arcs(self):
        np.testing.assert_allclose(rp.arcs(0), 0)
        a = rp.arcs(8).reshape(7, 33, 2)
        np.testing.assert_allclose(a[3], rp.grid(16) * 8)
        np.testing.assert_allclose(a[0, 1, 0], a[-1, 1, 0])
        self.assertAlmostEqual(a[0, 1, 1], -a[-1, 1, 1])
        self.assertTrue(a[-1, 1, 1] < 0)

    def test_scene_compatibility(self):
        tiles = np.zeros((64, 96, 25, 25), dtype="complex64")
        psf = np.zeros((9, 9))
        psf[4, 4] = 1

        def args():
            return tiles, psf, 32, 8, np.random.default_rng(140), 21

        a = original(*args(), 0.16)
        b = rp.inject(*args(), np.where(np.arange(32) % 2, 0.16, -0.16))
        for i in (0, 1, 3):
            np.testing.assert_allclose(a[i], b[i], atol=1e-6)

    def test_other_tracks_only(self):
        y = np.array([[1, 0], [2, 1]])
        ids = np.tile(np.array([1, 2, 0]), (2, 1, 2, 1))
        p = np.broadcast_to([0.7, 0.2, 0], ids.shape)
        target, blocked, vis = cf.labels((None, ids, p, None), y)
        np.testing.assert_allclose(target[:, 0], [[0.7, 0], [0.2, 0.7]])
        np.testing.assert_allclose(blocked[:, 0], [[0.2, 0.7], [0.7, 0]])
        np.testing.assert_array_equal(vis, y > 0)

    def test_objective(self):
        # The only positive choice has probability 1/4. A competitor
        # blocks another 1/4 of the mass, so the conditional is 1/3.
        x = torch.zeros(1, 1)
        p = torch.full((1, 1, 8), 0.5)
        args = (
            torch.zeros(8),
            x,
            p * 0,
            p * 2,
            x,
            p,
            p,
            torch.ones(1, 8, dtype=torch.bool),
        )
        self.assertAlmostEqual(cf.objective(*args, True).item(), np.log(3), places=6)
        self.assertAlmostEqual(cf.objective(*args, False).item(), np.log(4), places=6)

    def test_identity_calibration(self):
        rng = np.random.default_rng(140)
        ids = np.tile([1, 2, 3], (4, 231, 8, 1))
        data = rng.normal(size=(4, 231, 9)), ids, np.full(ids.shape, 0.1), np.arange(4)
        p = rng.dirichlet(np.ones(8), size=4)
        for a, b in zip(rp.motion(data, rp.nodes(p)), cf.correct(data, p, [0.0] * 8)):
            np.testing.assert_allclose(a, b)

    def test_unique_mode(self):
        q = np.array([[0.1, 0.7, 0.2], [0.15, 0.8, 0.05], [0.9, 0.1, 0]])
        np.testing.assert_array_equal(rt.decoded(q), [2, 1, 0])
        self.assertAlmostEqual(score(np.eye(3), np.arange(3))["f1"], 1.0)

    def test_magnitude_features(self):
        im = np.zeros((12, 40, 40))
        obs = [np.zeros((0, 4)) for _ in range(12)]
        obs[3] = np.array([[20.0, 20.0, 3.0, 1.0]])
        d = rt.magnitude(rp.load(1), im, obs, np.array([[0, 0], [1, 1]]), 1.0, 2.0, 1.0)
        self.assertEqual(d[0].shape, (1, 231, 9))
        self.assertTrue(np.isfinite(d[0]).all())
        np.testing.assert_array_equal(d[2], 0.0)

    def test_native_score(self):
        t = np.zeros((25, 25), complex)
        t[12, 12] = 7j
        z = rn.frame_score(t, np.array([[[12, 12], [2, 2]]]), np.array([[0.3, 0.7]]))
        self.assertAlmostEqual(z["near"], 0.3)


@unittest.skipUnless(shutil.which("g++"), "requires C++17")
class RateKernelTests(unittest.TestCase):
    def test_exact_conditional(self):
        with tempfile.TemporaryDirectory() as d:
            fn = bind(build(d))
            p = np.zeros((2, 2, 8, 3))
            p[:, :, -1, 0] = [[0.9, 0.5], [0.4, 0.6]]
            w = np.full((2, 2), 0.5)
            law = w, np.ones_like(p, int), p
            q = sample(fn, law, 140, 30000, 100)
            np.testing.assert_allclose(q[:, 1], [0.35 / 0.65, 0.15 / 0.65], atol=0.01)
            v = sample(fn, law, 140, 30000, 100, True)
            np.testing.assert_allclose(
                v[:, 0],
                [0.5 * (1 - 0.9 * 0.5) / 0.65, 0.5 * (1 - 0.4 * 0.7) / 0.65],
                atol=0.01,
            )
            small = tuple(x[:1] for x in law)
            np.testing.assert_allclose(sample(fn, small, 10), independent(small))
            with self.assertRaises(ValueError):
                sample(fn, (w, np.zeros_like(p, int), p), 40)
