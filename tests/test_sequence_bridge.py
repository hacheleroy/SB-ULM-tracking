import itertools, tempfile, unittest
import numpy as np
from scipy.special import softmax
from sbulm.sequence_bridge import compress, compile_draw, sample, marg


class Whole(unittest.TestCase):
    def test_exact_two_gaps(self):
        # Independent check using dense Gaussian precision and every path permutation.
        p = np.array([1.5, -0.6, 0.18, 0.9, 12.0])
        y = np.random.default_rng(7).normal(size=(9, 2, 2)) * 0.075
        y[2:4, 1] = np.nan
        y[6, 0] = np.nan
        with tempfile.TemporaryDirectory() as d:
            t, _, x = sample(
                compile_draw(d), y, p, 721, chains=2, burn=2, keep=16000, thin=1
            )
        z = compress(y)[0]
        A = np.eye(9) - p[0] * np.eye(9, k=-1) - p[1] * np.eye(9, k=-2)
        A[1, 0] = -p[3]
        A[1] *= np.sqrt(2 * p[4])
        A[2:] /= p[2]
        cov = np.linalg.inv(A.T @ A)
        choices = np.array(
            [[0, *v] for v in itertools.product(range(2), repeat=len(t) - 1)]
        )
        score = []
        for path in choices:
            ll = 0.0
            for j in (0, 1):
                u = z[np.arange(9), np.repeat(path, [1, 1, 2, 1, 1, 1, 1, 1]) ^ j]
                ok = np.isfinite(u[:, 0])
                K = cov[np.ix_(ok, ok)]
                ll -= (
                    0.5 * (u[ok] * np.linalg.solve(K, u[ok])).sum()
                    + np.linalg.slogdet(K)[1]
                )
            score.append(ll)
        # Compare the complete distribution, including correlated switches.
        ids = x.reshape(-1, len(t), 2)[:, 1:, 0] @ (2 ** np.arange(len(t) - 2, -1, -1))
        emp = np.bincount(ids, minlength=len(choices)) / len(ids)
        self.assertLess(abs(emp - softmax(score)).sum() / 2, 0.042)

    def test_overlap(self):
        y = np.ones((7, 4, 2))
        y[[2, 4], 0] = np.nan
        with self.assertRaises(ValueError):
            compress(y)

    def test_marginal(self):
        a = np.array([[0, 1, 2], [0, 2, 1]])
        np.testing.assert_allclose(
            marg(a, 3), [[1, 0, 0], [0, 0.5, 0.5], [0, 0.5, 0.5]]
        )
