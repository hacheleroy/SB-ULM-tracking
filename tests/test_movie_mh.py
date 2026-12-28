import itertools
import unittest
import torch
from sbulm.movie_mh import stats, change, proposal, logq
from sbulm.multi_time import logscore


class MovieTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(7)
        self.x = 0.15 * torch.randn((5, 1, 2, 3), generator=g, dtype=torch.double)
        self.m = torch.ones((5, 1, 2), dtype=torch.bool)
        self.m[1:3, 0, 1] = False
        self.m[3, 0, 0] = False
        self.p = [0.44, 0.125, 0.982, 7.98]
        self.R = torch.tensor([[0.013]], dtype=torch.double)
        self.bits = torch.tensor(list(itertools.product([False, True], repeat=4))).T

    def test_cut_ratios(self):
        ll, g = stats(self.x, self.m, self.R, self.p)
        u, v, _ = change(self.x, self.m, torch.eye(4, dtype=torch.bool))
        expected = logscore(u, v, self.R, self.p)
        torch.testing.assert_close(ll, logscore(self.x, self.m, self.R, self.p))
        torch.testing.assert_close(ll + g[:, 0], expected, atol=2e-6, rtol=1e-8)

    def test_detailed_balance(self):
        u, v, flip = change(self.x, self.m, self.bits)
        self.assertFalse(flip[0].any())
        a, b, _ = change(u, v, self.bits)
        torch.testing.assert_close(a, self.x.expand_as(a))
        self.assertTrue(torch.equal(b, self.m.expand_as(b)))
        ll, g = stats(u, v, self.R, self.p)
        diff = self.bits[:, :, None] ^ self.bits[:, None, :]
        q = logq(proposal(g, (0.65, -1.5))[:, :, None], diff).exp()
        torch.testing.assert_close(q.sum(1), torch.ones_like(ll))
        flux = ll.softmax(0)[:, None] * q
        P = q * torch.minimum(torch.ones_like(q), flux.T / flux)
        P += torch.diag(1 - P.sum(1))
        torch.testing.assert_close(ll.softmax(0) @ P, ll.softmax(0))

    def test_categorical_balance(self):
        from sbulm.movie_mh import density, sample

        u, v, _ = change(self.x, self.m, self.bits)
        ll, g = stats(u, v, self.R, self.p)
        diff = self.bits[:, :, None] ^ self.bits[:, None, :]
        for width in [2, 3, 8]:
            z = proposal(g, (0.65, 0))
            ok = torch.stack([r.sum(0) <= 1 for r in diff.split(width)]).all(0)
            q = (
                torch.stack(
                    [density(z, diff[:, :, j], width).exp() for j in range(len(ll))], 1
                )
                * ok
            )
            torch.testing.assert_close(q.sum(1), torch.ones_like(ll))
            flow = ll.softmax(0)[:, None] * q
            accept = torch.exp(
                (
                    ll[None]
                    - ll[:, None]
                    + q.T.clamp_min(1.0e-300).log()
                    - q.clamp_min(1.0e-300).log()
                ).clamp_max(0)
            )
            torch.testing.assert_close(flow * accept, (flow * accept).T)
            steps = sample(z, width, torch.Generator().manual_seed(7))
            for block in steps.split(width):
                self.assertTrue((block.sum(0) <= 1).all())
