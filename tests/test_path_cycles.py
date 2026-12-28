import unittest
import torch
from sbulm.path_cycles import (
    law,
    features,
    orbit,
    cuts,
    evaluate,
    draw,
    BANK,
    XOR,
    counts,
)


class MultiCut(unittest.TestCase):
    def test_flux(self):
        c = torch.tensor([[1, 4, 8]]).expand(8, 3)
        p = torch.arange(1, 9, dtype=torch.double)[XOR] / 36
        net = torch.nn.Linear(6, 1).double()
        with torch.no_grad():
            net.weight.fill_(0.35)
        for w in [None, 0.1, net]:
            q = law(p, features(p, c, 11), w)
            flow = (q * p[:, :1]).gather(1, XOR)
            torch.testing.assert_close(flow, flow.T)
            torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]))
        b = orbit(11, c[:1])[:, 0]
        self.assertTrue(torch.equal(b[:, XOR], b[:, :, None] ^ b[:, None, :]))

    def test_clock(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(11, 5, 2, 3, generator=gen)
        m = torch.rand(11, 5, 2, generator=gen) > 0.3
        flip = torch.rand(11, 5, 1, generator=gen) > 0.5
        a = cuts(x, m, gen.manual_seed(8))
        b = cuts(
            torch.where(flip[..., None], x.flip(2), x),
            torch.where(flip, m.flip(2), m),
            gen.manual_seed(8),
        )
        self.assertTrue(torch.equal(a, b))

    def test_risk(self):
        y = torch.arange(2).expand(1, 7, 2)
        a = y[:, None]
        s = dict(
            a=a,
            alt=a.flip(-1),
            idx=a * 0,
            flip=orbit(7, torch.tensor([[2, 3, 6]])).transpose(0, 1),
        )
        v = torch.ones_like(y, dtype=torch.bool)
        q = torch.arange(1, 9, dtype=torch.double)[None] / 36
        mu, risk, var = evaluate(q, s, v, y)
        ref = []
        for i in BANK:
            z = draw(s, (BANK == i).double()[None], torch.Generator())
            ref.append(counts(z))
        ref = torch.cat(ref)
        torch.testing.assert_close(mu[0], (ref * q.view(8, 1, 1, 1)).sum(0))
        errors = (ref[:, 1:] - ref[:1, 1:]).square().sum(-1).mean((1, 2))
        torch.testing.assert_close(risk, q @ errors)
        torch.testing.assert_close(
            (risk - var)[0], (mu[:, 1:] - ref[:1, 1:]).square().sum(-1).mean()
        )
