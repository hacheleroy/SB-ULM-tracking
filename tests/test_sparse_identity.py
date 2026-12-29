import itertools, tempfile, unittest
import numpy as np
from sbulm.sparse_identity import estimate, choose, compile_pass
from sbulm.path_identity import estimates


class SparseIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.fn = compile_pass(d)
        cls.z = np.array(
            [
                [-np.inf, 0.4, 0.5, 0.8, 0],
                [-np.inf, -np.inf, 0.6, 1.3, 0],
                [-np.inf, -np.inf, -np.inf, 1, 0],
                [-np.inf] * 4 + [0.0],
            ]
        )

    def test_exact_masks(self):
        z = self.z
        values = []
        weights = []
        masks = [choose(z, None, k, 7) for k in ["Raw", "Full", "Gini", "Random"]]
        for seq in itertools.product(range(5), repeat=4):
            real = [x for x in seq if x < 4]
            energy = z[range(4), seq].sum()
            if len(set(real)) != len(real) or not np.isfinite(energy):
                continue
            s = np.array([seq])
            results = [estimate(self.fn, z, s, m) for m in masks]
            ref = estimates(z, s)
            np.testing.assert_allclose(results[0], ref["Raw"][0])
            np.testing.assert_allclose(results[1], ref["Both"][0])
            values.append(results)
            weights.append(np.exp(energy))
        avg = np.average(values, axis=0, weights=weights)
        for a in avg[1:]:
            np.testing.assert_allclose(a, avg[0], atol=1.0e-12)

    def test_invalid(self):
        z = self.z.copy()
        mask = np.ones((2, 4))
        for seq in [[2, 2, 4, 4], [1, 8, 3, 4], [0, 2, 3, 4]]:
            with self.assertRaises(ValueError):
                estimate(self.fn, z, np.array([seq]), mask)
        z[3, 0] = 0
        with self.assertRaises(ValueError):
            estimate(self.fn, z, np.array([[1, 2, 3, 0]]), mask)
