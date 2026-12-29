import itertools, unittest
import numpy as np
from sbulm.reversible_tracks import acceptance, mode, pairs, policy, run_chain


class Balance(unittest.TestCase):
    def setUp(self):
        self.z = np.array(
            [
                [-np.inf, -np.inf, 1.0, -0.5, 0.0],
                [-np.inf, -np.inf, 0.2, 0.9, 0.0],
                [-np.inf] * 4 + [0.0],
                [-np.inf] * 4 + [0.0],
            ]
        )
        self.states = [
            (i, j, 4, 4)
            for i, j in itertools.product([2, 3, 4], repeat=2)
            if i != j or i == 4
        ]
        self.weight = lambda s: np.exp(sum(self.z[k, v] for k, v in enumerate(s)))

    def test_detailed_balance(self):
        self.assertEqual(pairs(self.z)[0], [(0, 1)])
        for s in self.states:
            t = (s[1], s[0], 4, 4)
            self.assertAlmostEqual(
                self.weight(s) * acceptance(self.z, s, 0, 1),
                self.weight(t) * acceptance(self.z, t, 0, 1),
            )

    def test_exact_marginals(self):
        p = sum(self.weight(s) * np.eye(5)[list(s)] for s in self.states) / sum(
            map(self.weight, self.states)
        )
        z = self.z
        for tag in ["Single", "Learned", "Uniform"]:
            a, log = run_chain(z, mode(z), policy(), tag, 56, blocks=4000)
            np.testing.assert_allclose(a, p, atol=0.025)
            self.assertTrue(log["merges"] and log["splits"])
            if tag != "Single":
                self.assertGreater(log["exchanges"], 0)

    def test_forbidden(self):
        z = self.z.copy()
        z[1, 2] = -np.inf
        self.assertEqual(acceptance(z, (2, 3, 4, 4), 0, 1), 0)
