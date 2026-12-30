import json
import tempfile
import unittest
import numpy as np
from sbulm.ultra_sr import (
    OUT,
    match,
    counts,
    metrics,
    links,
    trajectory_counts,
    compile_sparse,
    graph,
    frozen,
    context,
    transfer,
    observations,
)


class UltraTests(unittest.TestCase):
    def test_scoring(self):
        # Correct 1 mm, switched 2 mm, missed 3 mm and one false localization.
        a = np.zeros((3, 2))
        b = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
        u = np.array([9, 8, -1])
        v = np.array([9, 8, 7, 6])
        c = counts(a, b, u, v, np.array([0, 2, 3]))
        np.testing.assert_array_equal(c, [1, 2, 2, 1, 3, 4])
        self.assertAlmostEqual(metrics(c)["Jmap"], -2 / 3)
        self.assertEqual(len(links(np.array([-1]), np.array([-1]))[0]), 0)

    def test_match(self):
        # A greedy match for the first point would lose a feasible second match.
        a = np.array([[0.15, 0], [0.0, 0], [4.0, 0]])
        b = np.array([[5, 0.12, 0], [3, 0.30, 0]])
        labels, c = match(a, b, 0.2)
        np.testing.assert_array_equal(labels, [3, 5, -1])
        np.testing.assert_allclose(c, [2, 3, 2, 270])
        f, _, _ = observations(None, [b], 0.2, True)
        g, _, _ = observations(None, [b[::-1] * [3, 1, 1]], 0.2, True)
        np.testing.assert_array_equal(f[0], g[0])

    def test_return_is_not_a_clean_path(self):
        ids = [np.array([1, 2])] * 3
        p = trajectory_counts([np.array([1, 0])] * 2, ids, 2)
        self.assertEqual((p["correct"], p["clean"]), (2, 0))

    def test_specialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = compile_sparse(tmp)
            n, m = 21, 3
            rng = np.random.default_rng(42)
            i, j = np.where(rng.random((n, m)) < 0.6)
            s = rng.normal(size=len(i))
            z = np.full((n + m, n + m + 1), -np.inf)
            z[:, -1] = 0
            z[i, n + j] = s
            (_, _, x), h = context(z, np.r_[np.zeros(n), np.ones(m)])
            ptr, dest, base, y, _ = graph(n, m, i, j, s, lib)
            for k in range(n):
                l = ptr[k + 1] - ptr[k]
                np.testing.assert_allclose(
                    y[:, ptr[k] : ptr[k + 1]],
                    np.stack([x[k, :l], h[k, :l]]),
                    atol=1.0e-6,
                )
            # Two rows competing for one column. Three feasible states with masses 1,2,4.
            p = transfer(
                2,
                1,
                np.array([0, 1]),
                np.array([0, 0]),
                np.log([2.0, 4.0]),
                frozen(),
                lib,
                19,
                40000,
                10,
            )
            for name, v in p.items():
                np.testing.assert_allclose(v, [2 / 7, 4 / 7], atol=0.02, err_msg=name)

    def test_saved_denominators(self):
        result = json.loads((OUT / "ultra_sr.json").read_text())
        for key, gt in [("simu1", 77465), ("simu2", 275163)]:
            r = result[key]
            self.assertEqual(r["AVI"]["localization"][2], gt)
            self.assertEqual(len(r["long"]), 20)
            for regime in ("AVI", "Oracle"):
                table = r[regime]["methods"]
                self.assertEqual(len(set(v["truth"] for v in table.values())), 1)
                for v in table.values():
                    self.assertEqual(sum(b["tp"] for b in v["blocks"]), v["tp"])
                    self.assertLessEqual(v["tp"], min(v["pred"], v["truth"]))
                    self.assertTrue(-1 <= v["Jmap"] <= 1)
            for row in r["long"]:
                self.assertLessEqual(row["reachable"], row["positives"])
                self.assertAlmostEqual(
                    row["BP"]["sse"], row["continuation"]["0"]["sse"]
                )
