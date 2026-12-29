import unittest, itertools
import numpy as np
from sbulm.path_identity import estimates, invert


class PathIdentity(unittest.TestCase):
    def test_exact(self):
        z = np.array(
            [
                [-np.inf, 0.4, 0.5, 0.8, 0],
                [-np.inf, -np.inf, 0.6, 1.3, 0],
                [-np.inf, -np.inf, -np.inf, 1, 0],
                [-np.inf] * 4 + [0.0],
            ]
        )
        vals = []
        weights = []
        for seq in itertools.product(range(5), repeat=4):
            real = [x for x in seq if x < 4]
            energy = z[range(4), seq].sum()
            if len(set(real)) != len(real) or not np.isfinite(energy):
                continue
            s = np.array([seq])
            np.testing.assert_array_equal(invert(invert(s)), s)
            r = estimates(z, s)
            for pair, end in r.values():
                np.testing.assert_allclose(end.sum(1), 1)
                np.testing.assert_array_equal(np.tril(pair), 0)
            vals.append(list(r.values()))
            weights.append(np.exp(energy))
        avg = np.average(vals, axis=0, weights=weights)
        for k in [1, 2]:
            np.testing.assert_allclose(avg[k], avg[0], atol=1e-12)
            self.assertLess(
                np.average(np.square(vals), axis=0, weights=weights)[k, 0].sum(),
                avg[0, 0].sum(),
            )

    def test_skip(self):
        z = np.full((4, 5), -np.inf)
        z[:, -1] = z[0, 2] = z[2, 3] = 0
        r = estimates(z, np.tile([2, 4, 3, 4], (67, 1)))
        self.assertEqual(r["Raw"][0][0, 3], 1)
        self.assertEqual(r["Forward"][1][0, 3], 0.5)
        self.assertEqual(r["Both"][0][0, 1], 0)
        self.assertEqual(r["Both"][0][0, 3], 0.5)
        z[0, -1] = 1.0
        with self.assertRaises(ValueError):
            estimates(z, np.array([[2, 4, 3, 4]]))
