import unittest
import numpy as np
from sbulm import (
    renewal as rn,
    contrast_echo as ce,
    fragment_movies as fm,
    regime_study as study,
    revise,
)


class RenewalTests(unittest.TestCase):
    def make(self):
        return [
            (
                dict(start=np.array([0, 4, 9, 10])),
                dict(
                    birth=np.array([0, 10]),
                    end=np.array([11, 12]),
                    ids=np.array([0, 0, 0, 1]),
                    next=np.array([1, 2, -1, -1]),
                ),
                2,
            )
        ]

    def test_forward_recursion(self):
        model = rn.estimate(self.make())
        visits, events = rn.rates(model)
        self.assertAlmostEqual(events[:, 0].sum(), 1.0)
        np.testing.assert_allclose(visits, events.sum(1))
        rng = np.random.default_rng(17)
        total = np.zeros(48)
        for _ in range(2500):
            b, d, t = rn.simulate(model, rng)
            self.assertEqual(b, t[0])
            self.assertLessEqual(t[-1] + 2, d)
            total[t] += 1
        np.testing.assert_allclose(visits, total / 2500, atol=0.04)

    def test_held_tile_and_labels_do_not_change_regime(self):
        x = self.make()
        model = rn.estimate(x)
        alt = (np.roll(model[0], 5, axis=(0, 1)), model[1])
        rows = x * 64
        p, grp = rn.context(rows, [model, alt], np.linspace(0, 1, 21))
        rows[0] = (dict(start=np.full(20, 5)), None, None)
        q, _ = rn.context(rows, [model, alt], np.linspace(0, 1, 21))
        np.testing.assert_allclose(p[grp[0]], q[grp[0]])
        np.testing.assert_allclose(q.sum(1), 1)

    def test_global_phase(self):
        rng = np.random.default_rng(92)
        psf = np.zeros((25, 25), complex)
        psf[0, 0] = 1
        m, _ = fm.simulate(
            rng.normal(size=(48, 25, 25)) + 1j * rng.normal(size=(48, 25, 25)),
            psf,
            [np.ones(8, complex)],
            4,
            135,
        )
        delta = m.start[None, :] - m.start[:, None] - 2
        i, j = np.where((delta >= 2) & (delta <= 8))
        g = dict(i=i, j=j, h=delta[i, j])
        w = np.array([0.5, 0.5])
        a = ce.features(m, g, w)
        m.coef *= 1j
        m.residual *= 1j
        np.testing.assert_allclose(a, ce.features(m, g, w), atol=1.0e-6)

    def test_conditional_competition(self):
        i, j, y = np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([1, 2, -1])
        loss, n = study.ranking(i, j, y, np.log([3, 1, 1]))
        self.assertEqual(n, 1)
        self.assertAlmostEqual(np.exp(-loss), 0.75)

    def test_wrong_interior_identity(self):
        g = dict(time=np.arange(5), physical=np.array([1, 2, 3, 4, -1]))
        truth = [np.array([[1, 0, 0]]) for _ in range(5)]
        ids = [np.array([i]) for i in (1, 1, 2, 1, 1)]
        m = revise.metrics(g, g["physical"], ids, truth)
        self.assertEqual(m["4"], [1, 1, 1, 0])
