import unittest
import numpy as np
import torch
from sbulm.learned_sweep import (
    correct,
    features,
    init,
    gains,
    choose,
    N,
    I,
    J,
    training_gains,
    fit,
    simulate,
    paths,
)


class Learned(unittest.TestCase):
    def setUp(self):
        self.y, self.m, self.ids = simulate(144, 4, 12, [np.array([0.06, 0.7, -0.3])])
        self.w = torch.Tensor([0.5, 0.5, 1.0, 6.0, 0.5])
        self.h = paths(self.y, self.m, -torch.ones(5), count=4)

    def test_controlled_exchange(self):
        cost = torch.eye(N).neg()[None, :, :, None]
        gain = gains(cost)
        self.assertTrue((gain == -2).all())
        p = torch.arange(N)[None]
        gain[0, 4] = 5.0
        a = choose(p, gain[:, :, 0])
        self.assertEqual(int(a[0, I[4]]), int(J[4]))
        self.assertEqual((p != a).sum(), 2)

    def test_bijections_and_anchors(self):
        for seed in [None, 15]:
            a = correct(self.y, self.m, self.h, self.w, seed)
            self.assertTrue((a.sort(-1).values == torch.arange(N)).all())
            self.assertTrue((a[:, 0] == torch.arange(N)).all())
            torch.testing.assert_close(a, correct(self.y, self.m, self.h, self.w, seed))

    def test_missing(self):
        x = self.y.clone()
        x[~self.m] = 500
        torch.testing.assert_close(
            correct(self.y, self.m, self.h, self.w), correct(x, self.m, self.h, self.w)
        )

    def test_symmetric(self):
        a, b = init(self.y[:, 0]), init(self.y[:, -1])
        torch.testing.assert_close(features(a, b), features(b, a).transpose(1, 2))

    def test_objective(self):
        g = training_gains(self.y, self.m, self.ids)
        w = fit(g, False)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue((w[3:] == 0).all())
        self.assertLess(torch.logsumexp(g @ w.double(), 1).mean(), np.log(28))

    def test_history_weights(self):
        from sbulm.history_weights import affinity, posterior

        a = affinity(self.h, self.m)
        p, w = posterior(self.h, a, 0)
        torch.testing.assert_close(
            p, torch.nn.functional.one_hot(self.h, N).float().mean(2)
        )
        p, w = posterior(self.h, a, 30)
        torch.testing.assert_close(p.sum(2), torch.ones_like(p.sum(2)))
        torch.testing.assert_close(p.sum(3), torch.ones_like(p.sum(3)))
        for t in (2, 8):
            q = torch.nn.functional.one_hot(self.h[:, t], N).float()
            torch.testing.assert_close(p[:, t], (w[:, :, None, None] * q).sum(1))

    def test_invariant_vote(self):
        from sbulm.history_weights import affinity

        p = torch.tensor([3, 1, 0, 2])
        torch.testing.assert_close(
            affinity(self.h[:, :, p], self.m), affinity(self.h, self.m)[:, p]
        )
