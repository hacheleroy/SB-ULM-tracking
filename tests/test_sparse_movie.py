import unittest
import torch
from sbulm.sparse_movie import anchors, labels, remap, compose, features


class SparseTest(unittest.TestCase):
    def test_reverse_partition(self):
        gen = torch.Generator().manual_seed(151)
        y = torch.randn((3, 13, 16, 3), generator=gen)
        v = torch.rand(y.shape[:-1], generator=gen) > 0.3
        v[0] = False
        net = torch.nn.Linear(2, 1)
        a = torch.rand(6, 13, 16, generator=gen).argsort(-1)
        for policy in ["Random", "Close", "Learned"]:
            tick, sites = anchors(y, v, 2, 2, net, policy, gen)
            ids = labels(a, tick, sites)
            self.assertTrue(all(g.unique().numel() == 8 for g in ids))
            events = torch.randint(7, (12, 12), generator=gen)
            path, inv, rev = compose(events, 4)
            b = remap(a, ids, inv)
            self.assertTrue(torch.equal(labels(b, tick, sites), ids))
            self.assertTrue(torch.equal(a[:, 0], b[:, 0]))
            back = remap(b, labels(b, tick, sites), compose(rev, 4)[1])
            self.assertTrue(torch.equal(a, back))
            self.assertTrue(
                torch.equal(b.sort(-1).values, torch.arange(16).expand_as(b))
            )

    def test_features(self):
        d = torch.randn(16, 3)
        torch.testing.assert_close(features(d), features(-d))
        d2 = d.clone()
        d2[:, 2] += 2 * torch.pi
        torch.testing.assert_close(features(d), features(d2), atol=1e-6, rtol=1e-5)
