import unittest
import numpy as np
import torch
from sbulm.ulmshare import OBS, GAP, linear, matern, predict, sample


class TrackTests(unittest.TestCase):
    def test_gap(self):
        path = np.arange(11)[None, :, None] * np.array([3.0, -4.0])
        np.testing.assert_allclose(linear(path[:, OBS]), path[:, GAP])
        self.assertFalse(np.intersect1d(OBS, GAP).size)

    def test_translation(self):
        x = np.random.default_rng(22).normal(size=(3, 8, 2))
        np.testing.assert_allclose(matern(x + 37, 3, 0.01), 37 + matern(x, 3, 0.01))
        net = torch.nn.Linear(14, 16)
        p, s = predict(net, x, True)
        y, r = predict(net, x + 37, True)
        np.testing.assert_allclose(y, p + 37, atol=1e-5)
        np.testing.assert_allclose(s, r)

    def test_joint_draws(self):
        net = torch.nn.Linear(14, 16)
        torch.nn.init.zeros_(net.bias)
        x = np.zeros((6000, 8, 2))
        mean, scale = predict(net, x, True)
        draws = sample(net, x, np.random.default_rng(83))
        self.assertEqual(draws.shape, (6000, 3, 2))
        np.testing.assert_allclose(draws.mean(0), mean[0], atol=0.35)
        np.testing.assert_allclose(np.mean((draws - mean) ** 2) * 2, np.mean(scale**2), rtol=0.04)
