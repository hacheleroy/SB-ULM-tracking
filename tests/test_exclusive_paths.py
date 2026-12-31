import unittest
import itertools
import numpy as np
import torch
from sbulm.paired_paths import bridge, exact, moments, competing
from sbulm.exclusive_lifetime import conditional, simulate
from sbulm.lifetime_phase import Law, data, loss
from sbulm.prefix_lifetime import tilt
from sbulm.rca_delays import coherence, schedule, DELAYS


class BridgeChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.p = self.rng.dirichlet(np.ones(3), size=(2, 2, 3))
        self.w = self.rng.dirichlet(np.ones(2), size=2)

    def test_enumerate(self):
        for pin in (None, (2, 1, 2)):
            ans = np.zeros((2, 3))
            for u in itertools.product(range(3), repeat=6):
                a, b = np.array(u).reshape(2, 3)
                if ((a == b) & (a > 0)).any():
                    continue
                if pin and (a[2], b[2]) != pin[1:]:
                    continue
                mass = np.prod(
                    [
                        self.w[i] @ self.p[i][:, np.arange(3), q].prod(-1)
                        for i, q in enumerate([a, b])
                    ]
                )
                ans[0, a[1]] += mass
                ans[1, b[1]] += mass
            np.testing.assert_allclose(
                exact(self.w, self.p, 1, pin), ans / ans.sum(-1, keepdims=True)
            )

    def test_conditioned_draw(self):
        pin = (2, 0, 1)
        q, *_ = bridge(self.w, self.p, 20000, self.rng, pin)
        self.assertTrue((q[:, :, 2] == [0, 1]).all())
        self.assertFalse(((q[:, 0] == q[:, 1]) & (q[:, 0] > 0)).any())
        np.testing.assert_allclose(
            moments(q, 3, 0), exact(self.w, self.p, 0, pin), atol=0.015
        )
        with self.assertRaises(ValueError):
            bridge(self.w, self.p, 2, self.rng, (2, 1, 1))

    def test_gibbs_block(self):
        prior = self.rng.dirichlet(np.ones(8)).reshape(1, 2, 4)
        valid = np.ones((1, 3, 3), bool)
        valid[0, 1, 2] = False
        post, _, mu, s = conditional(prior, self.p[:1], valid)
        ref = np.zeros((3, 3))
        for v, d in itertools.product(range(2), range(4)):
            for q in itertools.product(range(3), repeat=d):
                full = list(q) + [0] * (3 - d)
                if full[1] == 2:
                    continue
                m = prior[0, v, d] * np.prod(self.p[0, v, np.arange(d), list(q)])
                ref[np.arange(3), full] += m
        np.testing.assert_allclose(mu[0], ref / ref.sum(1, keepdims=True))
        self.assertAlmostEqual(post.sum(), 1)
        self.assertTrue((np.diff(s) <= 0).all())

    def test_chain(self):
        prior = np.zeros((2, 2, 4))
        prior[:, :, -1] = self.w
        mean, _, _, q = simulate(prior, self.p, np.array([0, 0]), 2, 2000, 100)
        self.assertFalse(((q[0] == q[1]) & (q[0] > 0)).any())
        np.testing.assert_allclose(mean[:, 1], exact(self.w, self.p, 1), atol=0.035)
        np.testing.assert_allclose(tilt(prior, 3), prior)

    def test_features_do_not_use_labels(self):
        t = np.arange(12)
        obs = (t, np.c_[t, t], np.exp(1j * t) * 6)
        batch = data([(*obs, t * 0, np.ones((12, 8), bool), None)])
        other = data([(*obs, t * 0 - 1, np.zeros((12, 8), bool), None)])
        for k in (0, 1, 2, 5, 6):
            torch.testing.assert_close(batch[k], other[k])
        for mode in ["survival", "joint", "independent"]:
            self.assertTrue(torch.isfinite(loss(Law(mode), batch)))

    def test_correlation(self):
        a = np.exp(0.1j * np.arange(25))
        np.testing.assert_allclose(coherence(a, 2j * a, 3), 1j * np.exp(0.3j))
        np.testing.assert_allclose(coherence(a, 0 * a, 0), 0)

    def test_balanced(self):
        rows = schedule()
        self.assertEqual(len(rows), 1560)
        for k in range(10):
            self.assertEqual(
                {(r[3], r[4]) for r in rows if r[0] == k and r[2] == 0},
                set(itertools.product(["RC", "CR"], DELAYS)),
            )
        self.assertTrue(all(r[-1] - r[-2] == r[4] for r in rows))
        self.assertTrue(all(a[-1] < b[-2] for a, b in zip(rows, rows[1:])))
