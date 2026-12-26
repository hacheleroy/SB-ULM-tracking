from itertools import permutations
import unittest
import torch
import numpy as np
from sbulm.crowd_bridge import Balance, exact, draw, scenes


class Crowd(unittest.TestCase):
    def setUp(self):
        self.s, self.y = scenes(
            np.random.default_rng(411), 2, 3, [np.array([0.1, 0.2, -0.1])], 4
        )

    def test_exact(self):
        pp = list(permutations(range(3)))
        paths = [(j, k) for j in pp for k in pp]
        logits = torch.stack([self.s[:, range(3), j, k].sum(1) for j, k in paths], 1)
        w = logits.softmax(1)
        target, first = exact(self.s)
        mat = torch.eye(3, dtype=w.dtype)
        torch.testing.assert_close(
            target,
            torch.einsum(
                "bp,pij->bij", w, torch.stack([mat[list(k)] for _, k in paths])
            ),
        )
        torch.testing.assert_close(
            first,
            torch.einsum(
                "bp,pjk->bjk",
                w,
                torch.stack([torch.outer(mat[j[0]], mat[k[0]]) for j, k in paths]),
            ),
        )

    def test_equivariance(self):
        q = Balance()
        order = [2, 0, 1]
        torch.testing.assert_close(q(self.s[:, :, order, :]), q(self.s)[:, order])

    def test_bijections(self):
        p, e = draw(self.s, Balance(), 422)
        for k in (1, 2):
            torch.testing.assert_close(p.sum(k), torch.ones_like(p.sum(k)))
        self.assertTrue(((e >= 1) & (e <= 128.00001)).all())

    def test_uniform(self):
        p, e = draw(torch.zeros_like(self.s), Balance(), 25, count=2048)
        torch.testing.assert_close(e, e * 0 + 2048)
        self.assertLess(float((p - 1 / 3).abs().max()), 0.05)

    def test_correction(self):
        p, e = draw(self.s, Balance(), 45, count=4096)
        self.assertLess(float(abs(p - exact(self.s)[0]).max()), 0.04)
