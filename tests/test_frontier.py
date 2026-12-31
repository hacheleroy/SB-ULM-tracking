import itertools
import shutil
import tempfile
import unittest
import numpy as np
from sbulm.crowded_paths import order, conflicts, local
from sbulm.frontier import contract
from sbulm.collective_law import partition, marginals
from sbulm.timed_moves import compile_sampler, run, error
from sbulm.refresh_paths import update, simulate


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(135)
        self.p = self.rng.integers(4, size=(5, 4, 3))
        self.p[:, 0] = 0
        self.w = self.rng.dirichlet(np.ones(4), size=5)

    def test_joint_oracle(self):
        z, q, _ = contract(conflicts(self.p), self.w)
        ref = np.zeros_like(q)
        for ix in itertools.product(range(4), repeat=5):
            path = self.p[np.arange(5), ix]
            if all(len(set(col) - {0}) == np.count_nonzero(col) for col in path.T):
                ref[np.arange(5), ix] += self.w[np.arange(5), ix].prod()
        self.assertAlmostEqual(z, ref[0].sum())
        np.testing.assert_allclose(q, ref / z)

    def test_order(self):
        b = conflicts(self.p)
        z, q, _ = contract(b, self.w)
        for ix in [order(b), self.rng.permutation(5)]:
            v, a, _ = contract(conflicts(self.p[ix]), self.w[ix])
            self.assertAlmostEqual(z, v)
            np.testing.assert_allclose(q[ix], a)

    def test_previous_subset_reference(self):
        n = 7
        w = self.rng.dirichlet(np.ones(7), size=n)
        b = conflicts(np.broadcast_to(np.arange(7)[None, :, None], (n, 7, 1)))
        z, q, _ = contract(b, w)
        np.testing.assert_allclose(z, partition(w[None])[0])
        np.testing.assert_allclose(q, marginals(w[None])[0], atol=1e-12)

    def test_empty_and_infeasible(self):
        p = np.zeros((32, 8, 8), int)
        z, q, s = contract(conflicts(p), np.ones((32, 8)) / 8)
        self.assertEqual(max(s), 1)
        self.assertEqual(z, 1)
        np.testing.assert_allclose(q, 1 / 8)
        with self.assertRaises(ValueError):
            contract(conflicts(p + 1), np.ones((32, 8)) / 8)
        with self.assertRaises(OverflowError):
            contract(conflicts(self.p), self.w, 1)

    def test_local_support(self):
        d = np.array([[0.0, 1.0, 2.0, 2.3, 3.0]])
        j, a, lost = local(d, np.array([0.8]), 2)
        np.testing.assert_array_equal(j, [[1, 2, 3]])
        np.testing.assert_allclose(a.sum() + lost, 0.8)
        _, a, lost = local(d[:, :0], np.array([0.8]), 2)
        self.assertFalse(a.size)
        np.testing.assert_allclose(lost, 0.8)

    def test_velocity(self):
        p = np.array([[[0.4, 0.1], [0.3, 0.5]], [[0.5, 0.4], [0.1, 0.2]]])
        w, x = update(
            np.array([0.6, 0.4]), p, np.array([[[False, True], [True, False]]] * 2)
        )
        ref = np.array([0.6 * 0.6 * 0.5, 0.4 * 0.5 * 0.8])
        np.testing.assert_allclose(w, ref / ref.sum())
        np.testing.assert_allclose(x[0], [[0, 1 / 6], [0.6, 0]])

    def test_refresh_single(self):
        p = np.array([[[[0.4, 0.3, 0.2]], [[0.2, 0.2, 0.1]]]])
        ids = np.broadcast_to(np.array([1, 2, 3]), p.shape)
        q = simulate((np.array([[0.5, 0.5]]), ids, p), self.rng, 12, 2)
        np.testing.assert_allclose(q, [[0.3, 0.3, 0.25, 0.15]])

    def test_duplicate_endpoint(self):
        p = np.array([[[0, 1], [1, 1]]])
        se = error(
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 0.0]]),
            p[:, :, None, :] == p[:, None, :, :],
        )
        np.testing.assert_allclose(se, [2, 0])


@unittest.skipUnless(shutil.which("g++"), "requires a C++17 compiler")
class KernelTests(unittest.TestCase):
    def test_marginals(self):
        rng = np.random.default_rng(136)
        p = rng.integers(0, 7, (5, 8, 2))
        p[:, 0] = 0
        b = conflicts(p)
        _, ref, _ = contract(b, np.ones((5, 8)) / 8)
        with tempfile.TemporaryDirectory() as tmp:
            fn = compile_sampler(tmp)
            for mode in [0, 1, 2, 3]:
                q, info = run(
                    fn,
                    b,
                    mode,
                    [1, -0.4, 0.5] if mode == 2 else [1, 0, 0],
                    9,
                    1,
                    steps=30000,
                )
                self.assertEqual(info["steps"], 30000)
                np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
                np.testing.assert_allclose(q, ref, atol=0.012)
            with self.assertRaises(ValueError):
                run(fn, b[:, 1:].copy(), 1, [1, 0, 0], 9, 1)
