import unittest
import itertools
import numpy as np
import torch
from sbulm.collective_law import (
    partition,
    marginals,
    paths,
    features,
    choose,
    chain,
    sample_bridge,
)
from sbulm.lifetime_phase import Law, L
from sbulm.path_calibration import occupancy, risks
from sbulm.rca_pulse import response, iq_trace, basis, pulse


class Collective(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(134)
        self.p = self.rng.dirichlet(np.ones(4), size=4)

    def test_enumeration(self):
        expected = np.zeros_like(self.p)
        for labels in itertools.product(range(4), repeat=4):
            if len(set(labels) - {0}) != sum(j > 0 for j in labels):
                continue
            expected[np.arange(4), labels] += self.p[np.arange(4), labels].prod()
        np.testing.assert_allclose(partition(self.p[None]), expected.sum(1)[0])
        np.testing.assert_allclose(
            marginals(self.p[None])[0], expected / expected.sum(1, keepdims=True)
        )

    def test_backward(self):
        x = paths(np.broadcast_to(self.p, (12000, 1, 4, 4)), self.rng)[:, 0]
        np.testing.assert_allclose(
            np.eye(4)[x].mean(0), marginals(self.p[None])[0], atol=0.018
        )
        for j in range(1, 4):
            self.assertLessEqual(int((x == j).sum(1).max()), 1)

    def test_pins(self):
        w = np.ones((4, 3)) / 3
        p = self.rng.dirichlet(np.ones(4), size=(4, 3, 5))
        x, _ = sample_bridge(
            w, p, np.ones(8), self.rng, steps=32, pins=[(1, 4, 2), (2, 4, 3)]
        )
        self.assertTrue((x[:, 4, 1] == 2).all() and (x[:, 4, 2] == 3).all())
        with self.assertRaises(ValueError):
            sample_bridge(w, p, np.ones(8), self.rng, pins=[(1, 4, 2), (2, 4, 2)])

    def test_permutation(self):
        a = self.p[None]
        b = a[:, ::-1][:, :, [0, 3, 1, 2]]
        np.testing.assert_allclose(features(a), features(b))
        np.testing.assert_allclose(partition(a), partition(b))

    def test_pool_target(self):
        # Enumerate the augmented state space for an intentionally bad proxy.
        v = np.array(list(itertools.product([0, 1], repeat=3)))
        law = np.array([0.3, 0.7])
        truth = np.array([0.9, 0.2])
        f = np.log(np.array([0.1, 0.8])[v])
        seen = np.zeros(2)
        for u in [0, 0.999, 0.5, 0.15, 0.85]:

            class Fixed:
                def random(self, n):
                    return np.full(n, u)

            j, c = choose(np.ones(1), f[..., None], Fixed())
            q = np.exp(f) / np.exp(f).sum(1, keepdims=True)
            np.testing.assert_allclose(np.exp(c) * q[np.arange(len(j)), j], 1 / 3)
        for j in range(3):
            np.add.at(seen, v[:, j], law[v].prod(1) * truth[v[:, j]] / 3)
        np.testing.assert_allclose(seen, law * truth)

    def test_rejections(self):
        np.testing.assert_equal(chain(np.array([1, -6, 3]), [0.5, 0.5, 0.5]), [0, 0, 2])


class Scores(unittest.TestCase):
    def test_competing_occupancy(self):
        y = torch.tensor([[1] * L, [2] * L, [1] * L])
        g = torch.tensor([0, 0, 1])
        batch = [
            torch.zeros(3, 2, L, 6),
            torch.full((3, 2, L, 12), 1 / 12),
            torch.zeros(3, L, 12),
            y,
            torch.full((3,), L),
            g,
            torch.ones(3),
        ]
        a = occupancy(batch)
        self.assertTrue(
            a[:, 0, 0].all() and a[0, 0, 1] and not a[0, 0, 2] and a[2, 0, 2]
        )
        for mode in ["survival", "joint"]:
            m = Law(mode)
            val = sum(risks(m, batch + [a]))
            val.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))


class Pulse(unittest.TestCase):
    def test_zero_delay(self):
        a = response(0, "RC", 40, 1.2)
        b = response(0, "CR", 40, 1.2)
        np.testing.assert_allclose(a, b[:, :, ::-1])
        np.testing.assert_allclose(a, response(0, "RC", 40, 1.2, model="frozen"))
        np.testing.assert_allclose(np.linalg.norm(iq_trace(a)), np.linalg.norm(a))

    def test_zero_coherence(self):
        a, b = basis(response(1, "RC", 15, 2.4), 0)
        # Covariance action on an arbitrary vector agrees after relabelling.
        x = np.random.default_rng(1).normal(size=(13, a.shape[1], 1))
        cov = lambda h: h @ (h.conj().swapaxes(-1, -2) @ x)
        np.testing.assert_allclose(cov(a), cov(b), atol=1e-10)

    def test_motion_and_width(self):
        a = response(4, "RC", 40, 1.2)
        self.assertGreater(
            np.linalg.norm(a - response(4, "RC", 40, 1.2, model="frozen")), 1
        )
        self.assertTrue(pulse(0.22).sum() < pulse().sum())


class RangeWindow(unittest.TestCase):
    def test_arrival_window(self):
        from sbulm.rca_pulse import C, F, TIMES

        speed = 40
        lag = 0.001
        trace = iq_trace(response(1000 * lag, "RC", speed, 2.4)[0, :, 1, 0])
        dt = 1 / (len(F) * np.diff(F)[0])
        t = (np.argmax(np.linalg.norm(trace, axis=-1), axis=-1) - len(F) // 2) * dt
        # A full trajectory must fit the fast-time window without wrapping.
        reference = 2 * speed * (TIMES + lag) / C
        self.assertLess(np.max(abs(t - reference)), 1.1)
