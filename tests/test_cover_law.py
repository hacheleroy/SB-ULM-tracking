import unittest, json
import numpy as np
import torch
from sbulm.cover_law import Law, features, OUT, incidence, violations


class TestLaw(unittest.TestCase):
    def test_equivariance(self):
        r = np.random.default_rng(42)
        h = r.integers(2, size=(9, 27))
        v = r.normal(size=(2, 27))
        lag = np.arange(27)
        model = Law()
        model.load_state_dict(
            {
                k: torch.tensor(w)
                for k, w in json.loads((OUT / "cover_law.json").read_text())[
                    "weights"
                ].items()
            }
        )
        w = model(*features(h, v, lag))
        p = r.permutation(len(h))
        torch.testing.assert_close(
            w[p], model(*features(h[p], v, lag)), atol=2e-6, rtol=2e-5
        )
        self.assertTrue((w >= 0).all())
        self.assertAlmostEqual(w.sum().item(), 1, places=6)

    def test_single_cover(self):
        t = np.array([0, 1, 1, 2])
        ids = np.where(t[:, None] < t)
        h = incidence(np.array([[1, 3, 4, 4]]), t, ids)
        w = (
            Law()(*features(h, np.zeros((2, 5)), t[ids[1]] - t[ids[0]]))
            .detach()
            .numpy()
        )
        self.assertEqual(violations(w @ h, ids, t), (0, 0))
        self.assertEqual(w[0], 1)

    def test_repeat_variance(self):
        # Different supports require centering predictions, never weights.
        r = np.random.default_rng(7)
        w = r.dirichlet(np.ones(7), size=10)
        h = r.normal(size=(70, 30))
        center = np.eye(10) - 0.1
        a = (center[:, :, None] * w[None]).reshape(10, 70)
        x = (w[:, :, None] * h.reshape(10, 7, 30)).sum(1)
        self.assertAlmostEqual(((a @ (h @ h.T)) * a).sum() / 10, x.var(0).sum())
        rows = json.loads((OUT / "cover_law.json").read_text())["rows"]
        self.assertEqual(len(rows), 16)
        self.assertEqual({r["mouse"] for r in rows}, {11, 12})
