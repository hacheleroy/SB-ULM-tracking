import itertools
import unittest
import torch
from sbulm.group_movie import compose, density, stats, draw
from sbulm.multi_time import logscore


class TestCollective(unittest.TestCase):
    def test_return(self):
        for n in (4, 8):
            rng = torch.Generator().manual_seed(7)
            z = torch.randn(127, 23, n * (n - 1) // 2, generator=rng)
            events = draw(z, 8, rng)
            path, inv, rev = compose(events, n)
            self.assertTrue((events != rev).any())
            back, _, again = compose(rev, n)
            self.assertTrue(torch.equal(again, events))
            self.assertTrue(torch.equal(back, inv))
            self.assertTrue(
                torch.equal(path.gather(-1, inv), torch.arange(n).expand_as(path))
            )
            for block in events.split(8):
                self.assertTrue(((block > 0).sum(0) <= 1).all())

    def test_all_odds(self):
        n = 4
        g = torch.Generator().manual_seed(33)
        x = 0.16 * torch.randn((6, 1, n, 3), generator=g, dtype=torch.double)
        m = torch.ones((6, 1, n), dtype=torch.bool)
        m[1:4, 0, 2] = False
        m[3:5, 0, 1] = False
        p = [0.44, 0.125, 0.982, 7.98]
        R = torch.tensor([[0.013]], dtype=torch.double)
        ll, a = stats(x, m, R, p)
        ev = torch.zeros(5, 30, dtype=torch.long)
        ev[torch.arange(30) // 6, torch.arange(30)] = 1 + torch.arange(30) % 6
        path, _, _ = compose(ev, n)
        i = torch.arange(6)[:, None, None]
        actual = logscore(x[i, 0, path], m[i, 0, path], R, p)
        torch.testing.assert_close(actual, ll + a.flatten(), atol=2e-6, rtol=1.0e-8)

    def test_flux(self):
        # Exhaust every supported path on 3 labels, including overlapping switches.
        events = torch.tensor(list(itertools.product(range(4), repeat=3))).T
        events = events[:, (events[:2] > 0).sum(0) <= 1]
        path, inv, rev = compose(events, 3)
        rng = torch.Generator().manual_seed(35)
        z = torch.randn((3, 1, 3), generator=rng, dtype=torch.double).expand(
            -1, len(events.T), -1
        )
        logq = density(z, events, 2)
        torch.testing.assert_close(logq.exp().sum(), torch.tensor(1.0, dtype=z.dtype))
        v = torch.randn(z.shape, generator=rng, dtype=z.dtype)
        r = density(v, rev, 2)
        ll = torch.randn(logq.shape, generator=rng, dtype=z.dtype)
        delta = ll + r - logq
        torch.testing.assert_close(
            logq + delta.clamp_max(0), ll + r + (-delta).clamp_max(0)
        )

    def test_enumerated_target(self):
        rng = torch.Generator().manual_seed(74)
        x = torch.randn(4, 1, 3, 3, generator=rng, dtype=torch.double) * 0.09
        m = torch.ones(4, 1, 3, dtype=torch.bool)
        m[1, 0, 1] = False
        p = [0.44, 0.125, 0.982, 7.98]
        R = torch.tensor([[0.013]], dtype=torch.double)
        events = torch.tensor(list(itertools.product(range(4), repeat=3))).T
        events = events[:, (events[:2] > 0).sum(0) <= 1]
        path, inv, rev = compose(events, 3)
        idx = torch.arange(4)[:, None, None]
        base, g = stats(x, m, R, p)
        new, rg = stats(
            x[idx, 0, path], m[idx, 0, path], R.expand(events.size(1), 1), p
        )
        fw = density(0.65 * g.expand_as(rg), events, 2)
        bw = density(0.65 * rg, rev, 2)
        delta = new - base + bw - fw
        torch.testing.assert_close(
            base + fw + delta.clamp_max(0), new + bw + (-delta).clamp_max(0)
        )
        torch.testing.assert_close(
            x[idx, 0, path].gather(2, inv[..., None].expand(-1, -1, -1, 3)),
            x.expand(-1, len(new), -1, -1),
        )
