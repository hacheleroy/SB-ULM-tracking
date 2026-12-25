import unittest
import numpy as np
from scipy.special import softmax
from sbulm.prefix_bridge import transitions, law, draw
from sbulm.iq_crossing import templates, simulate, posterior, CASES, covariance, NOISE


class BridgeChecks(unittest.TestCase):
    def test_terminal(self):
        rng = np.random.default_rng(42)
        edges = [rng.normal(size=(2, 6**j, 6)) for j in range(3)]
        logits = sum(
            np.repeat(e.reshape(2, -1), 6 ** (2 - j), axis=1)
            for j, e in enumerate(edges)
        )
        p = softmax(logits, 1)
        k = transitions(edges, 2)
        np.testing.assert_allclose(law(k), p, atol=1e-12)
        i = draw(k, 182, 30000)
        q = np.bincount(i[0], minlength=216) / i.shape[1]
        self.assertLess(abs(q - p[0]).sum() / 2, 0.05)

    def test_local(self):
        edges = [np.zeros((1, 1, 6)), np.zeros((1, 6, 6))]
        edges[1][0, 0, :] = 6.0
        self.assertAlmostEqual(law(transitions(edges, 0))[0, :6].sum(), 1 / 6)
        self.assertGreater(law(transitions(edges, 1))[0, :6].sum(), 0.98)


class EchoChecks(unittest.TestCase):
    def test_ambiguity(self):
        pos, g = templates()
        np.testing.assert_array_equal(pos[:, 4], 0.0)
        obs = simulate(g, [2, 34, 41], 0.8, 392)
        p = posterior(g, obs, 0.0)
        np.testing.assert_allclose(p[:, CASES[:, 0] == 0].sum(1), 0.5, atol=1e-10)

    def test_marginal_likelihood(self):
        # Independent dense covariance check on a small cropped image.
        _, g = templates()
        g = g[[2, 15, 38], :, :, 72:93]
        obs = simulate(g, [0], 0.72, 901)
        scores = []
        for a in g:
            op = np.einsum("tbp,ts->tpsb", a, np.eye(9)).reshape(-1, 18)
            v = op @ covariance(0.72) @ op.T + NOISE**2 * np.eye(len(op))
            z = obs.ravel()
            scores.append(
                -np.linalg.slogdet(v)[1] - np.vdot(z, np.linalg.solve(v, z)).real
            )
        np.testing.assert_allclose(
            softmax(scores), posterior(g, obs, 0.72)[0], atol=1e-11
        )
