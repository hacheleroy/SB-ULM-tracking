import unittest
import torch
import numpy as np
from sbulm.merge_transport import (
    generate,
    paths,
    successors,
    quality,
    features,
    transition,
)


class TestMerge(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        i, j = torch.triu_indices(12, 12, offset=1)
        self.g = 12, i, j, torch.randn(len(i), 2), torch.randn(len(i), 13)

    def test_path_bijection(self):
        links = generate(transition(), self.g, 65, count=32)
        for r, p in zip(links, paths(links)):
            self.assertTrue(np.all(r > np.arange(len(r))))
            self.assertEqual(len(np.unique(p)), (r == 12).sum())
            np.testing.assert_array_equal(successors(p), r)

    def test_scores(self):
        a = np.array([[1, 2], [2, 2]])
        q = quality(a, a[0])
        self.assertEqual(q["brier"], 0.25)
        self.assertEqual(q["disagreement"], 0.5)
        self.assertEqual(q["distinct"], 2)

    def test_exclusion(self):
        n, i, j, _, _ = self.g
        done = torch.zeros(1, n, dtype=torch.bool)
        done[0, 0] = True
        r = torch.full((1, n), n)
        r[0, 0] = 5
        x, ok = features(self.g, r, done)
        torch.testing.assert_close(ok[0], (i != 0) & (j != 5))
