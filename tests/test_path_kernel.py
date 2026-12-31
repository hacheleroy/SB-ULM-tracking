import unittest
import numpy as np
import torch
from sbulm import (
    crossing_pairs as cp,
    path_kernel as pk,
    path_decisions as pd,
    corridor_rank as cr,
)
from sbulm.corridor_test import augment, covered


def scene():
    f = np.arange(36).reshape(12, 3).T.copy()
    x = np.c_[
        np.tile([0.0, 2.0, 20.0], 12), np.repeat(np.arange(12), 3), np.ones((36, 2))
    ]
    y = np.tile(np.arange(3)[:, None], (1, 8))
    y[[0, 1], 3:] = y[[1, 0], 3:]
    return dict(
        f=f,
        b=f.copy(),
        points=x,
        off=np.arange(0, 37, 3),
        y=y,
        i=np.arange(3),
        j=np.arange(3),
    )


class KernelTests(unittest.TestCase):
    def test_swap(self):
        r = scene()
        e, x = cp.candidates(r)
        g = cp.labels(r, e)
        self.assertEqual(g.max(), 10)
        self.assertEqual(x.shape, (8, 50))
        z, ix = cp.apply(r["f"][:, 4:], e, g.astype(float), 0)
        self.assertEqual(len(ix), 1)
        np.testing.assert_array_equal(z, cp.truth(r))

    def test_symmetry(self):
        r = scene()
        _, x = cp.candidates(r)
        r["f"] = r["f"][[1, 0, 2]]
        np.testing.assert_allclose(x, cp.candidates(r)[1])

    def test_empty(self):
        r = scene()
        r["f"][:, 4:] = -1
        e, x = cp.candidates(r)
        self.assertEqual(x.shape, (0, 50))
        self.assertEqual(len(cp.labels(r, e)), 0)

    def test_no_labels(self):
        r = scene()
        b = pk.build(r)
        d = cr.proposed(r, b)
        del r["y"]
        for k, v in pk.build(r).items():
            np.testing.assert_array_equal(b[k], v)
        for k, v in cr.proposed(r, b).items():
            np.testing.assert_array_equal(d[k], v)

    def test_unique(self):
        b = pk.build(scene())
        self.assertTrue((b["paths"][b["ptr"][:-1]] == 0).all())
        z = np.c_[b["owner"], b["paths"]]
        self.assertEqual(len(z), len(np.unique(z, axis=0)))

    def test_proper_score(self):
        r = scene()
        b = pk.build(r)
        b["y"] = cp.truth(r)
        data = pk.pack(b)
        net = pk.model()
        for param in net.parameters():
            param.data.zero_()
        ref = []
        for lo, hi, y in zip(b["ptr"][:-1], b["ptr"][1:], b["y"]):
            p = b["paths"][lo:hi] - 1
            exact = 1 + 1 / len(p) - 2 * (p == y).all(1).mean()
            frame = np.mean(
                [
                    (a[:, None] == a).mean() + 1 - 2 * (a == t).mean()
                    for a, t in zip(p.T, y)
                ]
            )
            ref.append(0.75 * frame + 0.25 * exact)
        loss = pk.cost(net, data, "whole")
        self.assertAlmostEqual(float(loss.detach()), np.mean(ref), places=5)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_conflicts(self):
        b = pk.build(scene())
        g = np.ones(len(b["owner"]))
        g[(b["paths"][:, 7] == 34)] = 2.0
        z = pd.greedy(b, g)
        self.assertEqual((z == 33).sum(), 1)
        self.assertEqual(len(np.unique(z[z >= 0])), int((z >= 0).sum()))

    def test_matched(self):
        r = scene()
        b = pk.build(r)
        b["y"] = cp.truth(r)
        target = r["f"][:, 4:].copy()
        target[2] = -1
        q = (b["paths"] == b["y"][b["owner"]] + 1).all(1).astype(float)
        m = pd.matched(b, q, target)
        self.assertEqual(m["proposed"], 2)
        self.assertEqual(m["exact"], 2)
        self.assertEqual(m["active"], 3)
        self.assertEqual(m["long_exact"], 2)

    def test_slots(self):
        d = dict(i=np.array([1, 1, 3, 3, 3, 7]))
        ix = cr.select(d, np.array([2.0, 3.0, 0.0, -1.0, 5.0, 1.0]), 1)
        np.testing.assert_array_equal(ix, [1, 4, 5])

    def test_new_links(self):
        r = scene()
        r["y"][0, -1] = 2
        b = pk.build(r)
        d = cr.proposed(r, b)
        self.assertEqual(d["x"].shape[1], 27)
        y = cp.truth(r)
        ix = cr.select(d, -d["dist"])
        expanded = pk.build(r, augment(r, d, ix))
        self.assertEqual(covered(expanded, y) - covered(b, y), 1)
