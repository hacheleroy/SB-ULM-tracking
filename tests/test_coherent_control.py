import unittest, json
import numpy as np
from sbulm.coherent_control import OUT, incidence, project, reconcile, violations


class Coherent(unittest.TestCase):
    def setUp(self):
        self.t = np.array([0, 1, 1, 2])
        self.s = np.array([[1, 3, 4, 4], [2, 4, 3, 4]])
        self.ids = np.where(self.t[:, None] < self.t)
        self.h = incidence(self.s, self.t, self.ids).astype(float)

    def test_complete_paths(self):
        np.testing.assert_array_equal(self.h, [[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]])
        for bad in [[1, 3, 3, 4], [1, 2, 4, 4], [0, 4, 4, 4]]:
            with self.assertRaises(ValueError):
                incidence(np.array([bad]), self.t, self.ids)

    def test_simplex_solution(self):
        a, b = self.h
        for y in [0.2 * a + 0.8 * b, np.array([1.2, 0.7, -0.1, 0.8, 0.6]), 3 * a - b]:
            expected = np.clip((y - a) @ (b - a) / np.sum((b - a) ** 2), 0, 1)
            p, w, gap = reconcile(self.s, self.t, self.ids, self.h.mean(0), y)
            np.testing.assert_allclose(w, [1 - expected, expected], atol=1e-10)
            np.testing.assert_allclose(p, w @ self.h, atol=1e-10)
            self.assertLess(gap, 1e-8)
            self.assertEqual(violations(p, self.ids, self.t), (0, 0))
            self.assertLessEqual(p[0] + p[3] - 1, p[2] + 1e-10)
        np.testing.assert_array_equal(project(self.h[:1], b)[0], a)

    def test_saved(self):
        rows = json.loads((OUT / "coherent_control.json").read_text())
        self.assertEqual(len(rows), 16)
        for r in rows:
            self.assertEqual(r["Coherent"]["exclusive"] + r["Coherent"]["bounds"], 0)
            self.assertEqual(len(r["ess"]), 6)
            self.assertTrue(all(1 - 1e-9 <= x <= 112 + 1e-9 for x in r["ess"]))
        self.assertGreater(sum(r["Clip"]["exclusive"] for r in rows), 0)
