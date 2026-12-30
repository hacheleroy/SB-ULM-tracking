import unittest
import numpy as np
from sbulm import fragment_law as f, local_innovations as loc


class FragmentTests(unittest.TestCase):
    def test_partial_matching_tree(self):
        # Two potential tails competing for one head.
        i = np.array([0, 1])
        p, stop = f.lr.beliefs(i, np.array([2, 2]), np.log([2.0, 3.0]), 3)
        np.testing.assert_allclose(p, [2 / 6, 3 / 6])
        np.testing.assert_allclose(p + stop[i], 1)

    def test_select_whole_cycles(self):
        physical = np.array([4, 5, 6, 7, -1, -1, -1, -1])
        neural = np.array([5, 4, 7, 6, -1, -1, -1, -1])
        mixed, random, counts = f.arbitrate(
            physical, neural, np.array([0.99, 0.49, 0.9, 0.2, 0, 0, 0, 0])
        )
        np.testing.assert_array_equal(mixed[:4], [5, 4, 6, 7])
        self.assertEqual(counts["adopted"], 1)
        self.assertEqual(len(set(random[:4])), 4)
        self.assertEqual((physical != random).sum(), 2)

    def test_appearance_uses_physical_coordinates(self):
        movie = np.zeros((2, 9, 11))
        movie[0, 3, 5] = 1
        movie[1, 4, 6] = 5
        a = f.patches(
            [np.array([[5, 3]]), np.array([[6, 4]])],
            movie,
            np.array([[0, 0], [1, 1]]),
            1,
        )
        np.testing.assert_allclose(a[0], a[1], atol=1e-6)


class InnovationTests(unittest.TestCase):
    def test_visible_only_and_phase(self):
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(2, 9, 25, 25)) + 1j * rng.normal(size=(2, 9, 25, 25))
        cov = np.eye(10) + 0.6
        model = np.broadcast_to(cov, (25, 25, 10, 10)), np.ones((25, 25))
        a, x, m = loc.context(model, obs)
        b, y, n = loc.context(model, 1j * obs)
        np.testing.assert_allclose(
            a, loc.iq.background(model, obs)[:, 5:20, 5:20].ravel()
        )
        np.testing.assert_allclose(1j * a, b, atol=1e-9)
        np.testing.assert_allclose(1j * x, y, atol=1e-9)
        np.testing.assert_array_equal(m, n)
        with self.assertRaises(ValueError):
            loc.context(model, obs[:, :8])

    def test_corrections_are_local(self):
        m = np.array([False, True])
        pred = loc.predict((np.ones(2), np.ones((2, 1)), m), {"local": np.ones(1)})
        np.testing.assert_array_equal(pred["local"], [1.0, 2.0])

    def test_replicate_weight(self):
        def row(v):
            return dict(
                scores={
                    "background": dict.fromkeys(
                        ("nmse", "peaks", "coherent", "scrambled"), v
                    )
                }
            )

        result = loc.summarize({"13": row(0), "15": row(1), "25": row(3)})
        self.assertEqual(result["summary"]["background"]["nmse"]["mean"], 1.0)


class PhaseTests(unittest.TestCase):
    def test_swapping_heads_negates_all_features(self):
        from sbulm.phase_reconnection import pairs

        rng = np.random.default_rng(40)
        x = rng.normal(size=(17, 6, 2, 2))
        z = rng.normal(size=(17, 6, 2)) + 1j * rng.normal(size=(17, 6, 2))
        a = pairs(x, z)
        x[:, 3:] = x[:, 3:, ::-1]
        z[:, 3:] = z[:, 3:, ::-1]
        np.testing.assert_allclose(pairs(x, z), -a, atol=1.0e-9)
