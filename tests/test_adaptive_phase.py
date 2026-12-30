import itertools
import unittest
import json
import numpy as np
import torch
from scipy.special import softmax
from sbulm.adaptive_phase import (
    OUT,
    sample,
    marginal,
    models,
    paths,
    observe,
    heads,
    decide,
    nll,
)


class TestAdaptive(unittest.TestCase):
    def test_exact_law(self):
        a = np.random.default_rng(1).normal(size=(3, 5))
        choices = np.array(
            [
                v
                for v in itertools.product(range(5), repeat=3)
                if len(set(j for j in v if j < 3)) == sum(j < 3 for j in v)
            ]
        )
        prob = softmax(a[np.arange(3), choices].sum(1))
        expected = (np.eye(5)[choices] * prob[:, None, None]).sum(0)
        np.testing.assert_allclose(marginal(a[None])[0], expected, atol=1e-10)
        np.testing.assert_allclose(
            nll(torch.tensor(a[None]), torch.tensor(choices[:1])), -np.log(prob[:1])
        )
        y = sample(np.tile(a, (12000, 1, 1)), np.random.default_rng(4))
        self.assertTrue(((y[:, :, None] == np.arange(3)).sum(1) <= 1).all())
        np.testing.assert_allclose(np.eye(5)[y].mean(0), expected, atol=0.018)

    def test_draw_endpoints_and_absence(self):
        x = np.zeros((1, 4, 2))
        t = np.array([[2, 6]])
        r = np.array([[[1.0, 1.0], [2.0, -1.0]]])
        a = paths(x, x, t, r, np.array([[1, 0, 2, 3]]), np.random.default_rng(3))
        np.testing.assert_allclose(a[0, [0, 1], [5, 1]], r[0, ::-1])
        np.testing.assert_array_equal(np.isfinite(a[0, :, :, 0]).sum(1), [6, 2, 6, 0])

    def test_observation_only(self):
        m = models()
        weights = json.loads((OUT / "adaptive_phase.json").read_text())["weights"]
        m.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        rng = np.random.default_rng(43)
        x, v, r = rng.normal(size=(3, 2, 4, 2))
        t = rng.integers(2, 7, (2, 4))
        prefix = np.exp(1j * rng.normal(size=(2, 4)))
        prefix = np.repeat(prefix[:, :, None], 4, axis=2)
        field = rng.normal(size=(2, 6, 25, 25)) + 1j * rng.normal(size=(2, 6, 25, 25))

        def infer(j, angle):
            obs = observe(x, v, t[:, j], r[:, j], prefix * angle, field * angle)
            return heads(m, obs)[0]["revised"].detach().numpy()

        a = infer(np.arange(4), 1)
        j = np.array([3, 1, 0, 2])
        np.testing.assert_allclose(infer(j, 1j), a[:, :, [*j, 4, 5]], atol=3e-6)
        p = marginal(a)
        np.testing.assert_allclose(p.sum(2), 1)
        self.assertTrue((p[:, :, :4].sum(1) <= 1 + 1e-10).all())
        self.assertTrue(((decide(p)[:, :, None] == np.arange(4)).sum(1) <= 1).all())
