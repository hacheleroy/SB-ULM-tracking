import unittest
import tempfile
from itertools import product
import numpy as np
from sbulm import policy_study as ps, capture_model as cm


class ConditionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.chain = staticmethod(ps.compile_chain(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_joint_matches_enumeration(self):
        # A cycle, a path and an isolated link, in scrambled order.
        i = np.array([0, 0, 1, 1, 2, 3, 3, 4])
        j = np.array([0, 1, 1, 0, 2, 2, 3, 4])
        s = np.array([-0.65, 1.5, 1.9, -1, 2, 0.3, -2, 0])
        for perm in [np.arange(8), np.random.default_rng(16).permutation(8)]:
            a, b, x = i[perm], j[perm], s[perm]
            model = ps.Chain(a, b, self.chain)
            z, p, r = model.infer(x, 40000)
            feasible = []
            for mask in product((False, True), repeat=len(a)):
                u = np.array(mask)
                if len(set(a[u])) == len(set(b[u])) == sum(mask):
                    feasible.append(mask)
            Y = np.array(feasible, dtype=float)
            w = np.exp(Y @ x)
            self.assertAlmostEqual(z, np.log(w.sum()))
            np.testing.assert_allclose(p, w @ Y / w.sum(), atol=1e-12)
            np.testing.assert_allclose(r.mean(0), p, atol=0.012)
            self.assertTrue(set(map(tuple, r)) <= set(feasible))

    def test_bad_graph(self):
        for i, j in [([0, 0, 0], [1, 2, 3]), ([0, 0], [1, 1])]:
            with self.assertRaises(ValueError):
                ps.Chain(np.array(i), np.array(j), self.chain)

    def test_bridge(self):
        g = dict(
            i=np.array([0, 0, 1, 2]),
            j=np.array([1, 2, 3, 3]),
            time=np.array([0, 1, 1, 2]),
        )
        z = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1]], bool)
        self.assertEqual([p for q, p in ps.bridge(g, z, 0, 3)], [[0, 1, 3], [0, 2, 3]])
        base = np.array([2, -1, 3, -1])
        for q in ps.sample_covers(g, ps.persistent_draws(g, z, base, 1.0, 7)):
            np.testing.assert_array_equal(q, base)

    def test_first_return(self):
        ids = list(map(np.array, [[1, 2, -1, 3], [1], [2], [1], [4], [3]]))
        np.testing.assert_array_equal(ps.first(ids), [4, 5, -1, -1, 6, -1, -1, -1, -1])

    def test_forward_backward(self):
        A = cm.kernel(0.85, np.array([[0.6, 0.4], [0.2, 0.8]]))
        E = cm.norm(np.arange(1, 16).reshape(3, 5))
        y = np.array([[1, 4, 0], [2, 2, 1]])
        p, g, c = cm.messages(y, A, E)
        total = np.zeros_like(A)
        for n, seq in enumerate(y):
            m = np.zeros((3, 3))
            w = 0
            transitions = np.zeros_like(A)
            for path in product(range(3), repeat=3):
                old = (0,) + path[:-1]
                prob = np.prod(A[list(old), list(path)] * E[list(path), seq])
                m[np.arange(3), path] += prob
                np.add.at(transitions, (list(old), list(path)), prob)
                w += prob
            np.testing.assert_allclose(g[:, n], m / w)
            self.assertAlmostEqual(w, p[np.arange(3), n, seq].prod())
            total += transitions / w
        np.testing.assert_allclose(c, total)

    def test_predict_before_update(self):
        A = cm.kernel(0.91, np.array([[0.9, 0.1], [0.3, 0.7]]))
        E = cm.norm(np.arange(1, 16).reshape(3, 5))
        y = np.array([[1, 4, 0], [1, 4, 1]])
        p, g, c = cm.messages(y, A, E)
        np.testing.assert_allclose(p[:, 0], p[:, 1])
        np.testing.assert_allclose(g.sum(-1), 1.0)
        self.assertTrue(np.all(np.diff(g[:, :, -1], axis=0) >= -1.0e-12))


if __name__ == "__main__":
    unittest.main()
