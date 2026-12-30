import itertools, json, unittest
import numpy as np
from sbulm.discrete_redraw import design, transport, tracks, OUT


class TestRedraw(unittest.TestCase):
    def setUp(self):
        z = np.full((4, 5), -np.inf)
        z[:, -1] = 0
        z[0, 2:4] = [2, 1]
        z[1, 2:4] = [1, -1]
        self.d = design(z, np.array([0, 0, 9, 10]))
        self.a = self.d[1].copy()
        self.a[0, :2] += [-2, 1]
        self.a[1, :2] += [0.5, 1.5]
        self.s = np.array(
            [
                [i, j, 4, 4]
                for i, j in itertools.product([2, 3, 4], repeat=2)
                if i == 4 or i != j
            ]
        )
        mass = np.exp(z[0, self.s[:, 0]] + z[1, self.s[:, 1]])
        self.pi = mass / mass.sum()

    def test_exact_balance(self):
        # Force every pair of states in a single full redraw and bracket
        # its analytic acceptance threshold with deterministic uniforms.
        d, _, _ = self.d
        paths = []
        probs = []
        for row in self.s:
            used = set()
            prob = 1.0
            u = []
            for j, y in enumerate(row):
                w = np.exp(self.a[j]) * np.array([v not in used for v in d[j]])
                p = w / w.sum()
                k = np.where(d[j] == y)[0][0]
                u.append(p[:k].sum() + 0.5 * p[k])
                prob *= p[k]
                if y < 4:
                    used.add(y)
            paths.append(u)
            probs.append(prob)
        self.assertAlmostEqual(sum(probs), 1.0)
        K = np.zeros((7, 7))
        for i, j in itertools.permutations(range(7), 2):
            acc = min(1.0, self.pi[j] * probs[i] / (self.pi[i] * probs[j]))
            for test, want in [(acc * 0.99, j), ((1 + acc) / 2, i)]:
                if test == 1:
                    continue
                uniforms = iter(paths[j] + [test])

                class Replay:
                    def random(self, m):
                        return np.array([next(uniforms)])

                new, _ = transport(self.d, self.a, self.s[i : i + 1], 4, Replay())
                np.testing.assert_array_equal(new[0], self.s[want])
            K[i, j] = probs[j] * acc
        K += np.diag(1 - K.sum(1))
        np.testing.assert_allclose(self.pi @ K, self.pi)

    def test_stationary_sweep(self):
        r = np.random.default_rng(77)
        s = self.s[r.choice(7, 150000, p=self.pi)]
        for b in [1, 2, 4]:
            out, _ = transport(self.d, self.a, s, b, r)
            freq = np.array([(out == a).all(1).mean() for a in self.s])
            np.testing.assert_allclose(freq, self.pi, atol=0.009)
        self.assertEqual(len(tracks(self.s, np.array([0, 0, 9, 10]))), 4)

    def test_saved(self):
        rows = json.loads((OUT / "discrete_redraw.json").read_text())["rows"]
        self.assertEqual(len(rows), 16)
        for r in rows:
            for tag in ["Proposal", "Learned8", "Cold3", "Long"]:
                a = r[tag]
                self.assertAlmostEqual(
                    a["mean_error"] + 5 * a["variance"] / 6, a["long"]
                )
                self.assertEqual(len(a["runs"]), 6)
