import itertools, unittest
import torch
from sbulm.parallel_flow import balance, cycles, midpoint, ratio, logits, logq, score


class Simultaneous(unittest.TestCase):
    def test_inverse(self):
        for n in range(2, 6):
            f = torch.tensor(list(itertools.product(range(n), repeat=n)))
            p, back = cycles(f)
            inv, r = cycles(back)
            self.assertTrue(torch.equal(f, r))
            self.assertTrue(torch.equal(p.gather(1, inv), torch.arange(n).expand_as(p)))

    def test_midpoint(self):
        y = torch.tensor([[1, 0, 3, 4, 2]]).repeat(256, 1)
        m = midpoint(y, torch.Generator().manual_seed(51))
        self.assertTrue(torch.equal(m.sort(1).values, torch.arange(5).expand_as(y)))
        self.assertEqual(len(torch.unique(m, dim=0)), 4)

    def test_flux(self):
        # Sum over all maps, including duplicate requests and incomplete cycles.
        n = 4
        f = torch.tensor(list(itertools.product(range(n), repeat=n)))
        bank = torch.tensor(list(itertools.permutations(range(n))))
        x = bank.repeat_interleave(len(f), 0)
        f = f.repeat(len(bank), 1)
        m = torch.randn(
            (1, n, n), generator=torch.Generator().manual_seed(11), dtype=torch.double
        ).expand(len(x), -1, -1)
        a = balance(m)
        net = torch.nn.Linear(7, 1)
        with torch.no_grad():
            net.weight.fill_(0.13)
        for t, h in [(0.0, 1.0), (0.0, 0.5), (0.5, 0.5)]:
            z = logits(a, x, net, t, h)
            y, d = ratio(m, a, x, z, f, net, t, h)
            p = logq(z, f).exp()
            flux = (score(m, x) + logq(z, f) + d.clamp_max(0)).exp()
            to = (bank[None] == y[:, None]).all(-1).double()
            F = (flux[:, None] * to).view(24, -1, 24).sum(1)
            torch.testing.assert_close(F, F.T)
            torch.testing.assert_close(
                p.view(24, -1).sum(1), torch.ones(24, dtype=p.dtype)
            )
