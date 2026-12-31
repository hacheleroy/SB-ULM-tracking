import tempfile, shutil, itertools, unittest
import numpy as np
import torch
from sbulm.hybrid_support import follow, extrapolate, support, coverage
from sbulm.splice_bank import bank, supervise
from sbulm.splice_fit import net, loss, pack
from sbulm.splice_gibbs import Bridge, build, brier, independent, decode
from sbulm.splice_study import physical, empirical, control, valid_sample, record


def toy():
    off = np.arange(13) * 2
    z = np.arange(24).reshape(12, 2).T
    xy = np.arange(24)
    points = np.stack([xy // 2, xy % 2, np.ones(24), np.ones(24)], 1)
    row = dict(
        f=z,
        b=z,
        off=off,
        points=points,
        i=np.array([0, 0, 1, 1]),
        j=np.array([0, 1, 0, 1]),
        physical=np.array([1, 0, 0, 1], bool),
    )
    b = bank(row)
    b["y"] = np.tile(np.array([[0], [1]]), (1, 8))
    return b


class BankTests(unittest.TestCase):
    def test_follow_skip(self):
        a = follow(
            np.array([2, -1, 3, -1]), np.array([0, 0, 2, 3]), np.array([0, 1]), 4
        )
        np.testing.assert_array_equal(a, [[0, -1, 2, 3], [1, -1, -1, -1]])

    def test_extrapolation(self):
        xy = np.array([[1, 2], [5, 6]])
        a = np.full((2, 12), -1)
        a[:, 7] = 0
        a[0, 9] = 1
        np.testing.assert_allclose(extrapolate(a, xy, 10, 11), [[9, 10], [1, 2]])

    def test_physical_containment(self):
        b = toy()
        phys = physical(b)
        np.testing.assert_array_equal(decode(b, phys), [0, 1])
        self.assertEqual(brier(b, phys), 0)
        x = record(b, phys, 0.25)
        self.assertEqual(x["hard"]["correct"], 2)
        self.assertEqual(x["selected"]["lost"], 0)
        mid, end = supervise(b, b["y"])
        self.assertTrue(mid[end[b["group"]]].any())
        self.assertEqual(b["paths"].shape, (40, 8))
        self.assertTrue((b["paths"][b["group"] == 3, :7] == 0).all(1).any())

    def test_unavailable_labels(self):
        b = toy()
        b["y"][0, -1] = 9
        self.assertEqual(brier(b, physical(b)), 1.0)
        obj = loss(net(), pack(b))
        self.assertTrue(torch.isfinite(obj))
        obj.backward()

    def test_private_null_and_uniform_index_correction(self):
        b = toy()
        offset = -np.log(np.bincount(b["group"])[b["group"]])
        np.testing.assert_allclose(independent(b, np.exp(offset)), 1 / 3)
        w = control(b, empirical([b]), offset)
        self.assertTrue((w > 0).all())
        np.testing.assert_allclose(np.bincount(b["src"], weights=independent(b, w)), 1)

    def test_hard_conflicts(self):
        b = toy()
        q = np.array([0.05, 0.1, 0.9, 0.05, 0.8, 0.1])
        out = decode(b, q)
        self.assertEqual(out[0], 0)
        self.assertNotEqual(out[1], 0)

    def test_current_support_counts(self):
        from sbulm.retention_law import read

        for row, ref in zip(read("hybrid_support"), read("rate_physical"), strict=True):
            self.assertEqual((row["k"], row["start"]), (ref["k"], ref["start"]))
            self.assertEqual(
                row["union"], row["old"] + ref["correct"] - ref["physical_in"]
            )
            self.assertLessEqual(row["union"], row["expanded"])
            self.assertLessEqual(row["expanded"], row["true"])


@unittest.skipUnless(shutil.which("g++"), "C++17 required")
class HeatBath(unittest.TestCase):
    def test_exact_small_posterior(self):
        b = toy()
        w = np.random.default_rng(123).uniform(0.25, 1.5, len(b["paths"]))
        exact = np.zeros(len(b["src"]))
        for a, j in itertools.product(range(20), range(20, 40)):
            if not set(b["paths"][a]).intersection(b["paths"][j]) - {0}:
                exact[b["group"][[a, j]]] += w[a] * w[j]
        exact *= 2 / exact.sum()
        with tempfile.TemporaryDirectory() as tmp:
            fn = build(tmp)
            kernel = Bridge(fn, b)
            q, idx, count, ms = kernel.sample(w, 133, -60000)
            self.assertEqual(count, 60000)
            np.testing.assert_allclose(q, exact, atol=0.012)
            valid_sample(b, idx)
            with self.assertRaises(ValueError):
                kernel.sample(-w, 0, -1)
            b["paths"][0, 0] = 5
            with self.assertRaises(ValueError):
                Bridge(fn, b)
