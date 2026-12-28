import unittest
import torch
from sbulm.path_marginals import counts, scores


class Marginals(unittest.TestCase):
    def test_invisible(self):
        truth = torch.arange(3).expand(1, 128, 3)
        visible = torch.ones_like(truth, dtype=torch.bool)
        visible[:, 32, :2] = False
        h = truth[:, :, None].expand(1, 128, 2, 3).clone()
        h[:, 32, 0] = torch.tensor([1, 0, 2])
        h[:, 127, 1] = torch.tensor([1, 0, 2])
        p = counts(h)
        self.assertTrue(torch.all(p.sum(-1) == 1))
        r = scores(p, truth, visible)
        self.assertEqual(r["middle"], [0.0])
        self.assertAlmostEqual(r["path"][0], 1 / (127 * 3 - 2))
        self.assertAlmostEqual(r["end"][0], 1 / 3)

    def test_invalid_assignment(self):
        with self.assertRaises(ValueError):
            counts(torch.zeros(1, 2, 3, 4, dtype=torch.int64))
