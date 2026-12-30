import json
import unittest
import numpy as np
import torch
from sbulm.acoustic_bridge import (
    OUT,
    STATES,
    ACTIVE,
    Ratio,
    posterior,
    draw,
    mixture_weight,
    inverse,
    transition,
    first_law,
    equivalent_chains,
    geometry,
    bank,
    prior,
    probes,
    load_models,
)


class AcousticTests(unittest.TestCase):
    def test_anchors_and_inversion(self):
        T = transition([0.76, 0.66, 0.77], [0.36, 0.41, 0.38])
        q = first_law(T, 4)
        for M in (T, *equivalent_chains(T)):
            u = M[0, 1]
            v = u * M[1, 2]
            np.testing.assert_allclose(inverse(q, q[3] / q[2], u, v), M, atol=1.0e-12)
        with self.assertRaises(ValueError):
            inverse(q, q[3] / q[2], 0.01, 0.5)
        a = np.array([[0.4, 0.4, 0.2], [0.1, 0.2, 0.7]])
        p = np.linspace(0, 1, 13)
        np.testing.assert_allclose(
            mixture_weight((1 - p[:, None]) * a[0] + p[:, None] * a[1], a),
            p,
            atol=1.0e-9,
        )
        with self.assertRaises(ValueError):
            mixture_weight(np.ones((1, 2)), np.full((2, 2), 0.5))

    def test_permutation_and_phase(self):
        rng = np.random.default_rng(42)
        g = geometry(5, rng)
        p = bank(g, 4, rng)
        y = rng.normal(size=(5, 3, 17, 17)) + 1j * rng.normal(size=(5, 3, 17, 17))
        phase = rng.normal(size=(5, 2))
        obs = probes(y, phase, p)
        np.testing.assert_allclose(
            obs, probes(y * np.exp(1j * 0.7), phase + 0.7, p), atol=1.0e-6
        )
        x = torch.from_numpy(obs)
        model = Ratio()
        lookup = [
            np.flatnonzero(np.all(STATES == row[::-1], axis=1))[0] for row in STATES
        ]
        torch.testing.assert_close(model(x.flip(2)), model(x)[:, lookup])
        np.testing.assert_allclose(
            prior(g[1][:, ::-1], g[2]), prior(g[1], g[2])[:, lookup]
        )
        e = Ratio(3)
        torch.testing.assert_close(e(x), e(torch.from_numpy(probes(y, phase + 1, p))))

    def test_posterior_and_sampling(self):
        rng = np.random.default_rng(34)
        g = geometry(3, rng)
        p = prior(*g[1:])
        xy = bank(g, 7, rng)
        q = posterior(torch.tensor(np.log(p)), torch.zeros(3, len(STATES), 7)).numpy()
        np.testing.assert_allclose(q.sum(2), p)
        s, x = draw(q, xy, rng, 5000)
        self.assertFalse(((s[:, :, 0] == s[:, :, 1]) & (s[:, :, 1] >= 2)).any())
        np.testing.assert_array_equal(np.isfinite(x).all((3, 4)), s > 0)
        np.testing.assert_allclose((s > 0).mean(1), p @ ACTIVE, atol=0.03)

    def test_saved(self):
        data = json.loads((OUT / "acoustic_bridge.json").read_text())
        models = load_models(data)
        self.assertEqual(len(models), 3)
        for model in models.values():
            scores = model(torch.randn(3, 5, 2, 3, 9))
            self.assertEqual(scores.shape, (3, 14, 5))
            self.assertTrue(torch.isfinite(scores).all())
        for m in ["11", "12"]:
            ev = data[m]["evaluation"]
            self.assertEqual(len(ev), 4)
            for e in ev.values():
                self.assertEqual(
                    e["Position"]["double"], ev["standard"]["Position"]["double"]
                )
                for n, r in e.items():
                    self.assertEqual(r["n"], 2048)
                    self.assertTrue(0 <= r["matched10"] <= 1)
                    self.assertEqual(len(r["presence"]["bins"]), 10)
