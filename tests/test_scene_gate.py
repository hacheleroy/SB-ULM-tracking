import itertools
import unittest
import numpy as np
from sbulm import scene_gate as sg


class GateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(9001)
        self.p, self.q = self.rng.dirichlet(np.ones(10), size=(2, 5, 8))
        self.y = self.rng.integers(10, size=(5, 8))

    def test_quadratic_and_constant(self):
        a, b, c = sg.quadratic(self.p, self.q, self.y)

        def risk(w):
            p = sg.mix(self.p, self.q, w)
            return ((p - np.eye(10)[self.y]) ** 2).sum(-1).mean(1)

        w = self.rng.random(5)
        np.testing.assert_allclose(risk(w), c + w * (a * w - 2 * b))
        const = sg.constant(a, b)
        self.assertLessEqual(
            risk(const).mean(),
            min(risk(t).mean() for t in np.linspace(0, 1, 51)) + 1.0e-12,
        )
        shuffled = np.mean([risk(u) for u in itertools.permutations(w, 5)], axis=0)
        np.testing.assert_allclose(shuffled, c + a * np.mean(w**2) - 2 * b * w.mean())

    def test_scene_weight_preserves_exclusion(self):
        logits = self.rng.normal(size=(2, 7, 8, 10))
        p, q = map(sg.ap.marginal, logits)
        z = sg.mix(p, q, np.linspace(0, 1, 7))
        np.testing.assert_equal(z[0], p[0])
        np.testing.assert_equal(z[-1], q[-1])
        np.testing.assert_allclose(z.sum(2), 1.0)
        self.assertLessEqual(z[:, :, :8].sum(1).max(), 1.0 + 1.0e-10)
        with self.assertRaises(ValueError):
            sg.mix(p, q, -0.01)

    def test_gate_learns_known_weight(self):
        x = np.linspace(-2.0, 2.0, 101)[:, None]
        target = sg.expit(1.7 * x[:, 0] - 0.45)
        a = self.rng.uniform(0.25, 0.9, len(x))
        model = sg.fit_gate(x, a, a * target, 0.0)
        np.testing.assert_allclose(sg.gate(x, model), target, atol=2.0e-5)

    def test_features_respect_source_order_and_global_phase(self):
        rng = self.rng
        x, v, r = rng.normal(size=(3, 5, 8, 2))
        t = rng.integers(2, 7, (5, 8))
        ref = np.exp(1j * rng.normal(size=(5, 8, 4)))
        field = rng.normal(size=(5, 6, 25, 25)) + 1j * rng.normal(size=(5, 6, 25, 25))
        cfg = dict(psf=np.eye(25))
        f = sg.acoustic_features((x, v, t, r, ref, field), cfg)
        phase = np.exp(0.95j)
        perm = rng.permutation(8)
        f2 = sg.acoustic_features(
            (x[:, perm], v[:, perm], t, r, ref[:, perm] * phase, field * phase), cfg
        )
        np.testing.assert_allclose(f, f2, atol=1.0e-10)

    def test_identical_experts(self):
        a, b, c = sg.quadratic(self.p, self.p, self.y)
        self.assertTrue(np.all(a == 0))
        self.assertTrue(np.all(b == 0))
        self.assertEqual(sg.constant(a, b), 0.0)
