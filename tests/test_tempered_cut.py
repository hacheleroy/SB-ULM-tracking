import itertools, unittest
import torch
from sbulm.tempered_cut import path, lightness, tl, Bridge


class Temper(unittest.TestCase):
    def test_balance(self):
        m = torch.randn(
            4, 4, dtype=torch.double, generator=torch.Generator().manual_seed(24)
        )
        p = torch.tensor(list(itertools.permutations(range(4))))
        scores = m[p].diagonal(dim1=1, dim2=2).sum(1)
        target = scores.softmax(0)
        torch.testing.assert_close(lightness(m[p]), lightness(m[None]).expand(24))
        # Enumerate every forward path and rejection on a four-track cut.
        i, j = torch.triu_indices(4, 4, 1)
        pair = torch.arange(4).repeat(6, 1)
        pair[torch.arange(6), i] = j
        pair[torch.arange(6), j] = i
        dst = (p[:, pair][:, :, None, :] == p[None, None]).all(-1).long().argmax(2)

        def kernel(beta):
            a = tl.accepted(m[p] * beta, m.new_tensor([1.0, 0.3, -0.1]))
            return m.new_zeros(24, 24).scatter_(1, dst, a) + torch.diag(1 - a.sum(1))

        h = kernel(0.7)
        g = kernel(0.4)
        weight = h[:, :, None, None] * g[None, :, :, None] * h[None, None, :, :]
        d = scores[None, :] - scores[:, None]
        logratio = (
            0.3 * d[:, :, None, None]
            + 0.6 * d[None, :, :, None]
            + 0.3 * d[None, None, :, :]
        )
        flux = target[:, None] * (weight * logratio.clamp_max(0).exp()).sum((1, 2))
        torch.testing.assert_close(flux, flux.T, atol=1e-12, rtol=1e-12)

    def test_cold(self):
        m = torch.randn(90, 6, 6, dtype=torch.double)
        p, pr = path(
            m, torch.Generator().manual_seed(19), m.new_zeros(3), m.new_ones(90)
        )
        self.assertTrue((pr == 1).all())
        torch.testing.assert_close(p.sort(1).values, torch.arange(6).expand(90, -1))

    def test_stationary(self):
        n = 30000
        m = torch.tensor([[0.6, 0.0], [0.0, 0.6]], dtype=torch.double)
        rng = torch.Generator().manual_seed(762)
        p0 = torch.sigmoid(torch.tensor(1.2))
        h = (torch.rand(n, generator=rng) > p0).long()
        h = torch.stack((h, 1 - h), 1)
        move = Bridge((m.new_tensor([0.1]), m.new_tensor([0.35, 0.55])))
        z, _ = move(m[h], h, rng, m.new_tensor([2.0, 0.0, 0.0]))
        self.assertAlmostEqual(
            float((z[:, 0] == 0).double().mean()), float(p0), delta=0.01
        )
