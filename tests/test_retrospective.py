import unittest
import torch
import numpy as np
from sbulm.retrospective import N, anchor, swap, smooth, simulate, endpoint, paths


class Retrospective(unittest.TestCase):
    def setUp(self):
        self.x, self.v, self.ids = simulate(77, 3, 14, [np.arange(5) * 0.05])
        self.h = paths(self.x, self.v, torch.tensor([-2.0, -1.0, -5.0, -3.0, -1.0]), 5)

    def test_swap(self):
        a = torch.arange(N)[None]
        cost = 20 * (1 - torch.eye(N))[None]
        self.assertTrue(torch.equal(swap(cost, a, 2), a))
        order = [1, 0, 2, 3, 4, 5, 6, 7]
        self.assertTrue(torch.equal(swap(cost[:, order], a, 2), a[:, order]))
        self.assertTrue(torch.equal(swap(cost[:, order], a, 50), a))

    def test_bijections(self):
        for h in smooth(self.x, self.v, self.h):
            self.assertTrue((h.sort(-1).values == torch.arange(N)).all())
            self.assertTrue((h[:, 0] == torch.arange(N)).all())

    def test_anchor(self):
        p = torch.tensor([2, 4, 3, 7, 5, 6, 1, 0])
        torch.testing.assert_close(anchor(p[self.h]), self.h)

    def test_blind_to_missing(self):
        x = self.x.clone()
        x[~self.v] = 200
        torch.testing.assert_close(
            smooth(x, self.v, self.h), smooth(self.x, self.v, self.h)
        )

    def test_truth(self):
        h = self.ids[:, :, None].expand(-1, -1, 4, -1)
        self.assertTrue(endpoint(h, self.ids).all())
