import json
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from sbulm.visibility import (
    OUT,
    transition,
    first_law,
    equivalent_chains,
    forecast,
    first_event,
    gap_audit,
    gap_report,
    propagate,
    draw_bridge,
    bridge_kernel,
    draw_paths,
    frozen,
)


class TestVisibility(unittest.TestCase):
    def test_renewal_law(self):
        T = transition([0.98, 0.91, 0.85], [0.9, 0.45, 0.2])
        q = first_law(T, 16)
        self.assertAlmostEqual(q[0], 0.98 * 0.9)
        self.assertAlmostEqual(q[1], 0.98 * 0.1 * 0.91 * 0.45)
        self.assertAlmostEqual(q[2], 0.98 * 0.1 * 0.91 * 0.55 * 0.85 * 0.2)
        np.testing.assert_allclose(q[3:], q[2:-1] * 0.85 * 0.8)
        self.assertLess(q.sum(), 1)
        a, b = equivalent_chains(T)
        for m in (a, b):
            self.assertTrue(m.min() > -1e-12)
            np.testing.assert_allclose(m.sum(1), 1)
            np.testing.assert_allclose(first_law(m, 16), q)
        self.assertGreater(abs(forecast(a, 8)[2] - forecast(b, 8)[2]), 0.01)

    def test_first_return_and_false_proposals(self):
        ids = [np.array(a) for a in [[1, 2, -1, 3], [2], [4], [1, 2], [1, 2]]]
        gt = [np.column_stack([a[a >= 0]]) for a in ids]
        when, dest, _, _ = first_event(ids, gt, 0, 4)
        np.testing.assert_array_equal(when, [3, 1, 0, 0])
        np.testing.assert_array_equal(dest, [0, 0, -1, -1])
        offsets = np.r_[0, np.cumsum(list(map(len, ids)))]
        mat = csr_matrix(([0.7, 0.9, 0.4], ([0, 1, 3], [6, 7, 5])), shape=(10, 10))
        s = gap_report(gap_audit(mat, offsets, ids, gt))
        self.assertEqual(
            (s["sources"], s["gaps"], s["correct"], s["false"]), (3, 1, 1, 1)
        )
        self.assertEqual(s["ap"], 0.5)
        self.assertEqual(s["top1"], 1)

    def test_multiple_skips(self):
        p = np.zeros((5, 5))
        p[0, 1:] = [0.3, 0.2, 0.1, 0.05]
        p[1, 4] = 0.2
        p[2, 4] = 0.4
        p[3, 4] = 0.1
        np.testing.assert_allclose(
            propagate(csr_matrix(p), np.arange(6), 0, 4), [[0.2]]
        )

    def test_bridge_covariance(self):
        cov = np.array([[0.4, 0.15], [0.15, 0.9]])
        draws = draw_bridge(
            [0.0, 0.0], [4.0, -4.0], 4, cov, np.random.default_rng(42), 40000
        )
        np.testing.assert_allclose(
            draws.mean(0), [[1, -1], [2, -2], [3, -3]], atol=0.015
        )
        np.testing.assert_allclose(
            np.cov(draws.reshape(-1, 6).T), np.kron(bridge_kernel(4), cov), atol=0.015
        )

    def test_feasible_paths_and_saved_benchmark(self):
        data = json.loads((OUT / "visibility.json").read_text())
        prev = json.loads((OUT / "persistence.json").read_text())
        for k, key in enumerate(("simu1", "simu2")):
            d = data[key]
            for tag, r in d["results"].items():
                self.assertEqual(r["gap"]["gaps"], [2641, 14317][k])
                self.assertEqual(
                    r["gap"]["gaps"], sum(b["gap"]["gaps"] for b in r["blocks"])
                )
                self.assertEqual(r["identity"]["overshoot"], 0)
                if tag in ("Adaptive", "Plus6"):
                    self.assertAlmostEqual(
                        r["identity"]["brier"], prev[key]["field"][tag]["8"]["brier"]
                    )
        frames = [
            np.array([[0.1 * t, 0, 3, 0.8], [0.8 - 0.1 * t, 0, 3, 0.7]])
            for t in range(6)
        ]
        a = data["simu1"]
        for s, mid in draw_paths(
            frames, 0.27, a["law"], a["bridge"]["covariance"], frozen(), 82, 32
        ):
            children = s[s < len(s)]
            self.assertEqual(len(children), len(set(children)))
            for i, j in enumerate(s):
                if j == len(s):
                    continue
                g = j // 2 - i // 2
                self.assertTrue(1 <= g <= 4)
                if g > 1:
                    self.assertEqual(mid[i].shape, (g - 1, 2))
