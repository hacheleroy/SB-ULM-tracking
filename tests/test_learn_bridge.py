import unittest
import numpy as np
from sbulm.learn_bridge import *
from sbulm.iq_crossing import posterior


class Checks(unittest.TestCase):
    def test_bridge_weights(self):
        obs = cohort(9192, 3, 0.24, 0.0)
        net = nn.Linear(14, 1)
        net.weight.data.zero_()
        net.bias.data.zero_()
        w = np.array([1.0, 0.5, 0.4])
        ids, r = propose(net, w, obs, 0.24, 64, 78)
        lp, x, _ = prepare(obs, 0.24)
        k = transitions([a[..., 0] for a in x], 1)
        k[:2] = [softmax(f @ w, -1) for f in x[:2]]
        np.testing.assert_array_equal(draw(k, 78, 64), ids)
        ix = (np.arange(3)[:, None], ids)
        np.testing.assert_allclose(
            r, softmax(lp[ix] - np.log(law(k)[ix]), -1), atol=1.0e-10
        )

    def test_marginal(self):
        _, g = templates()
        y = simulate(g, [2, 22, 44], 0.65, 137)
        a = joint(g, y)
        np.testing.assert_allclose(a.sum((1, 2)), 1.0)
        for j, r in enumerate(GRID):
            np.testing.assert_allclose(
                a[:, j] / a[:, j].sum(1, keepdims=True), posterior(g, y, r), atol=1e-10
            )
        np.testing.assert_allclose(joint(g, y, [0])[:, 0, :25].sum(1), 0.5)
