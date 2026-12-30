import itertools
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sbulm import utility_cover as uc, magnitude_cover as mc, echo_law


class UtilityTests(unittest.TestCase):
    def test_stop_penalty(self):
        i, j = np.array([0, 0, 1, 1]), np.array([2, 3, 2, 3])
        s = np.array([0.1, -0.3, 0.4, 0.6])
        a = np.array([0.5, 0.2, 0.8, 0.4])

        def value(y):
            return s[y[i] == j].sum() + a[y < 0].sum() - 1.3 * (sum(y < 0) - 3.2) ** 2

        q = uc.solve(4, i, j, s, a, 3.2, 2.6)
        ref = max(
            (
                np.array([r, t, -1, -1])
                for r, t in itertools.product([-1, 2, 3], repeat=2)
                if r != t or r < 0
            ),
            key=value,
        )
        np.testing.assert_array_equal(q, ref)

    def test_equivariance(self):
        rng = np.random.default_rng(108)
        n = 18
        t = np.arange(n) // 3 * 4
        lag = t[None, :] - t[:, None]
        i, j = np.where((lag > 0) & (lag <= 8))
        g = dict(
            start=t,
            pos=rng.normal(size=(n, 3, 2)),
            coef=rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)),
            variance=np.ones((n, 3)),
            i=i,
            j=j,
        )
        for name, d in [("motion", 5), ("amplitude", 4), ("hold", 4), ("full", 4)]:
            g[name] = rng.random((len(i), d))
        x = uc.features(g)[1]
        beta = rng.normal(size=x.shape[1])
        noise = rng.gumbel(size=len(i))
        stop = rng.gumbel(size=n)
        q = uc.solve(n, i, j, x @ beta + noise, stop, 4.0, 1.0)
        for _ in range(20):
            p = rng.permutation(n)
            inv = p.argsort()
            e = rng.permutation(len(i))
            h = {
                k: v[p] if k in ("start", "pos", "coef", "variance") else v[e]
                for k, v in g.items()
            }
            h["i"], h["j"] = inv[i[e]], inv[j[e]]
            z = uc.features(h)[1]
            np.testing.assert_allclose(z, x[e], atol=1.0e-8)
            np.testing.assert_allclose(uc.count_features(g), uc.count_features(h))
            v = uc.solve(n, h["i"], h["j"], z @ beta + noise[e], stop[p], 4.0, 1.0)
            np.testing.assert_array_equal(np.where(v < 0, -1, p[v]), q[p])

    def test_sparse_competition(self):
        rng = np.random.default_rng(208)
        with tempfile.TemporaryDirectory() as folder:
            fn = mc.compile_solver(folder)
            for n in [1, 3, 9, 33, 75]:
                for _ in range(15):
                    i, j = np.where(rng.random((n, n + 3)) < 0.26)
                    solver = mc.Fast(SimpleNamespace(i=i, j=j), fn)
                    s = rng.normal(size=len(i))
                    fast = solver.pick(s)
                    ref = mc.Assignment.pick(solver, s)
                    self.assertAlmostEqual(s[fast].sum(), s[ref].sum(), places=9)
                    self.assertEqual(len(set(i[fast])), len(fast))
                    self.assertEqual(len(set(j[fast])), len(fast))
                    self.assertGreaterEqual(
                        s[fast].sum() + 1.0e-8, s[solver.ordered(s)].sum()
                    )

    def test_iq_rotation(self):
        x = torch.randn(50, 7, dtype=torch.complex64)
        net = echo_law.Echo()
        torch.testing.assert_close(net(x), net(1j * x))

    def test_constant_movie(self):
        bank = mc.histogram(np.full((10, 17, 17), 11, dtype=np.uint8))
        self.assertTrue(np.isfinite(bank).all())
        self.assertLess(abs(bank[:, 0, 0]).max(), 0.01)
