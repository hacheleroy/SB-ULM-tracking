import itertools, tempfile, unittest
import numpy as np
from sbulm.neural_control import compile_control, terms
from sbulm.path_identity import estimates


class Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.fn = compile_control(d)
        cls.t = np.array([0, 1, 1, 2, 4])
        z = np.where(
            cls.t[:, None] < cls.t[None, :], np.arange(25).reshape(5, 5) / 12, -np.inf
        )
        cls.z = np.column_stack([z, np.zeros(5)])

    def test_exact(self):
        z = self.z
        covers = []
        weights = []
        values = []
        for seq in itertools.product(*[np.flatnonzero(np.isfinite(row)) for row in z]):
            actual = [i for i in seq if i < 5]
            if len(set(actual)) != len(actual):
                continue
            s = np.array([seq])
            covers.append(seq)
            weights.append(np.exp(z[range(5), seq].sum()))
            v = terms(self.fn, z, s, self.t)
            ref = estimates(z, s)
            np.testing.assert_allclose(v[0], ref["Raw"][0])
            np.testing.assert_allclose(v[0] + v[1], ref["Both"][0], atol=1.0e-12)
            values.append(v)
        values = np.stack(values)
        covers = np.stack(covers)
        np.testing.assert_allclose(np.average(values[:, 1:], 0, weights), 0, atol=1e-12)
        for k, s in enumerate(covers):
            change = np.zeros((5, 5))
            for i in range(5):
                keep = np.delete(covers != s, i, 1).sum(1) == 0
                change += (
                    np.average(values[keep, 0], 0, np.array(weights)[keep])
                    - values[k, 0]
                )
            change /= np.maximum(1, self.t[None, :] - self.t[:, None])
            np.testing.assert_allclose(values[k, 2], change, atol=1e-12)
            bounded = values[k, 0] + change
            self.assertTrue(((bounded >= -1.0e-12) & (bounded <= 1 + 1.0e-12)).all())

    def test_invalid(self):
        for s in [[3, 3, 5, 5, 5], [2, 1, 5, 5, 5]]:
            with self.assertRaises(ValueError):
                terms(self.fn, self.z, np.array([s]), self.t)
        with self.assertRaises(ValueError):
            terms(self.fn, self.z, np.full((1, 5), 5), -self.t)
