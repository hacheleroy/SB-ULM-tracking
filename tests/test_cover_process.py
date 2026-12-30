import itertools
import unittest

import numpy as np
import torch

from sbulm import cover_process as cp, cover_scores as cs, blind_field as field


class CoverTests(unittest.TestCase):
    def graph(self):
        r = np.random.default_rng(7)
        start = np.array([0, 0, 5, 10])
        i, j = np.array([0, 1, 2]), np.array([2, 2, 3])

        def z(d):
            return r.normal(size=(3, d))

        return cp.lookahead(
            dict(
                start=start,
                i=i,
                j=j,
                pos=r.normal(size=(4, 3, 2)),
                coef=r.normal(size=(4, 3)) + 1j * r.normal(size=(4, 3)),
                variance=np.ones((4, 3)),
                motion=abs(z(5)),
                amplitude=z(4),
                full=z(4),
                hold=z(4),
            )
        )

    def test_normalization_and_sampling(self):
        g = self.graph()
        torch.manual_seed(81)
        parts = cp.teacher(g, np.full(4, -1))[0]
        nets = {
            k: cp.Expert(cp.inputs(parts, k).shape[1])
            for k in ("motion", "static", "joint", "amplitude")
        }
        r = np.array([0.2, 0.7, 0.9, 0.1])
        q = cp.generate(g, nets, [(3, r)], 24000, np.random.default_rng(53))[-1]
        total = 0.0
        for head, z in itertools.product([-1, 0, 1], [-1, 3]):
            y = np.array([-1, -1, z, -1])
            if head >= 0:
                y[head] = 2
            a, b = [cp.conditional(nets[k], k, g, y) for k in ("amplitude", "joint")]
            p = np.prod((1 - r) * a + r * b)
            total += p
            self.assertAlmostEqual(p, (q == y).all(1).mean(), delta=0.012)
        self.assertAlmostEqual(total, 1, places=6)
        self.assertFalse(((q[:, 0] == 2) & (q[:, 1] == 2)).any())

    def test_fixed_marginals(self):
        q = np.array([[2, -1, 3, -1], [-1, 2, -1, -1], [2, -1, -1, -1], [-1, 2, 3, -1]])
        np.testing.assert_array_equal(cs.counts(q), cs.counts(cs.reassemble(q)))
        np.testing.assert_array_equal(
            cs.counts(q), cs.counts(cs.shuffle(q, np.random.default_rng(134)))
        )
        np.testing.assert_array_equal(cs.hop(q[0]), [3, -1, -1, -1])
        self.assertAlmostEqual(cs.kernel(np.repeat(q[:1], 8, axis=0), q[0])["joint"], 0)

    def test_without_phase(self):
        g = self.graph()
        y = np.array([2, -1, 3, -1])
        a = cp.inputs(cp.teacher(g, y)[0], "amplitude")
        g["coef"] *= 1j
        g["full"] *= 0
        g["hold"] *= 0
        np.testing.assert_allclose(a, cp.inputs(cp.teacher(g, y)[0], "amplitude"))
        self.assertTrue(
            np.all(
                cp.gate(g, (np.zeros(8), np.ones(8), np.r_[-10.0, np.zeros(8)])) == 0
            )
        )

    def test_mask_and_equivariance(self):
        movie = np.zeros((20, 200, 200), np.complex64)
        obs, y = field.iq.split(movie, 0)
        movie[4::10] = 5j
        other, z = field.iq.split(movie, 0)
        np.testing.assert_array_equal(obs, other)
        self.assertTrue(torch.all(y != z))
        model = field.Field()
        rng = np.random.default_rng(6)
        a = rng.normal(size=32)
        b = rng.normal(size=(32, 29))
        params = model(*field.design((a, b, None)))
        rotated = model(*field.design((a * 1j, b * 1j, None)))
        torch.testing.assert_close(rotated[1], 1j * params[1])
        torch.testing.assert_close(
            field.loss(params, z[:32]), field.loss(rotated, 1j * z[:32])
        )
