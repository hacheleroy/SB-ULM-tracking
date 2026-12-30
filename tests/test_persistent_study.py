import unittest
import numpy as np
import torch
from sbulm import (
    path_objective as po,
    exchange_bridge as eb,
    elevation_design as el,
    angle_return as ar,
)


class PersistentTests(unittest.TestCase):
    def test_dag_including_skip(self):
        a = torch.tensor([0, 1, 0])
        b = torch.tensor([1, 2, 2])
        z = torch.tensor([0.4, 0.6, 0.2], dtype=torch.double, requires_grad=True)
        groups = [(a[k], b[k], k) for k in (torch.tensor([0, 1]), torch.tensor([2]))]
        p = po.propagate(3, groups, z, 3)
        self.assertAlmostEqual(float(p[2][0].detach()), 0.44)
        self.assertEqual(float(p[3][0].detach()), 0.0)
        p[2][0].backward()
        np.testing.assert_allclose(z.grad.numpy(), [0.6, 0.4, 1.0])

    def test_splits_plus_identity_swap(self):
        # Two independently cut tracks reconnect across a common time boundary.
        base = np.array([2, 3, -1, -1, 6, 7, -1, -1])
        root = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        a, b = np.array([2, 3]), np.array([5, 4])
        race = eb.race(base, root, a, b, np.ones(2), np.random.default_rng(2))
        q = eb.merge(base, race, 100.0)
        np.testing.assert_array_equal(q, [2, 3, 5, 4, 6, 7, -1, -1])
        np.testing.assert_array_equal(eb.components(q), [7, 6, 7, 6, 6, 7, 6, 7])
        np.testing.assert_array_equal(eb.merge(base, race, 0), base)

    def test_exclusivity_and_same_root_invariance(self):
        rng = np.random.default_rng(8)
        t = np.repeat(np.arange(12), 5)
        i, j = np.where(
            ((t[None, :] - t[:, None]) > 0) & ((t[None, :] - t[:, None]) <= 2)
        )
        for _ in range(50):
            base = np.where(
                (t < 11) & (rng.random(len(t)) < 0.6), np.arange(len(t)) + 5, -1
            )
            root = np.arange(len(t)) % 5
            race = eb.race(base, root, i, j, np.ones(len(i)), rng)
            q = eb.merge(base, race, 4)
            self.assertEqual(len(set(q[q >= 0])), (q >= 0).sum())
            old = eb.components(base)
            new = eb.components(q)
            same = lambda a: a[:, None] == a[None, :]
            np.testing.assert_array_equal(same(old), same(new) & same(root))

    def test_lifting_agrees_with_tracing(self):
        t = np.repeat(np.arange(70), 2)
        q = np.arange(len(t)) + 2
        q[0] = 4
        q[2] = -1
        q[-2:] = -1
        for h, a, b in zip(
            eb.ps.LAGS, eb.endpoints(t, q, eb.ps.LAGS), eb.ps.trace(t, q)
        ):
            np.testing.assert_array_equal(a, b[: len(a)])
            self.assertEqual(len(a), 2 * (70 - h))

    def test_truth_and_full_score(self):
        y = eb.truth([np.array([1, 4, -1]), np.array([4, 1])], 1)
        np.testing.assert_array_equal(y, [4, 3, -1])
        m = np.tile(y, (4, 1))
        self.assertEqual(eb.score(m, y)[1], 0)
        self.assertEqual(eb.score(m, np.full(3, -1))[1], 4)

    def test_angle_phase_and_fisher(self):
        for key, (d, b) in el.DESIGNS.items():
            z = 0.28
            y = el.manifold(z, d, b)
            np.testing.assert_allclose(y[1] / y[0], np.exp(2 * z * (d + 1j * b)))
            self.assertAlmostEqual(
                float(el.information(0, d, b)), 2 * np.exp(-d * d) * (d * d + b * b)
            )
            a, c = el.signals(30, 7, 10, key)
            if key == "azimuth":
                np.testing.assert_allclose(a, c, atol=1e-12)
            else:
                self.assertGreater(np.linalg.norm(a - c), 0)

    def test_steering_alias_removed_by_offset(self):
        for d in (0, 0.65):
            h = el.manifold(np.array([0, np.pi / el.BETA]), d, el.BETA)
            ratio = h[:, 1] / h[:, 0]
            self.assertEqual(bool(np.isclose(ratio[0], ratio[1])), d == 0)

    def test_future_mask(self):
        tiles = np.zeros((1, 48, 25, 25), complex)
        tiles[0, 10, 8, 9] = 6
        loc, y, _ = ar.events(tiles)
        x = ar.extract(tiles, loc)
        tiles[0, 14, 8, 9] = 7
        _, y2, _ = ar.events(tiles)
        self.assertEqual(y[0], 0)
        self.assertEqual(y2[0], 1)
        np.testing.assert_array_equal(ar.extract(tiles, loc), x)
        self.assertEqual(x.shape, (1, 5, 3, 3))


if __name__ == "__main__":
    unittest.main()
