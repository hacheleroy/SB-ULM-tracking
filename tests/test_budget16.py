import unittest, torch
from sbulm.budget16 import features, Blocks, Dense, scenes, initialize
from sbulm.budget_report import select


class Scale(unittest.TestCase):
    def test_invariance(self):
        g = torch.Generator().manual_seed(631)
        m = torch.randn(6, 16, 16, dtype=torch.double, generator=g)
        p = torch.rand(6, 16, generator=g).argsort(1)
        torch.testing.assert_close(
            features(m), features(m.gather(1, p[:, :, None].expand_as(m)))
        )
        w = torch.ones(2, 3, dtype=m.dtype)
        for step in [Blocks(None), Blocks(m.new_ones(4)), Dense()]:
            z, _ = step(m, p, g, w)
            self.assertTrue(torch.equal(z.sort(1).values, p.sort(1).values))
        d = Dense()
        self.assertEqual(len(d.p), 1240)
        for i in [0, 120, 1239]:
            inv = (d.p == d.p[i].argsort()).all(1).nonzero().item()
            r = m[:, d.p[i]]
            gain = (r - m).diagonal(dim1=1, dim2=2).sum(1)
            torch.testing.assert_close(
                d.weights(m, w)[:, i], gain.exp() * d.weights(r, w)[:, inv]
            )

    def test_simulation_and_cutoff(self):
        y, v, h = scenes([[0.12, -0.04]], 42, b=2, T=8)
        self.assertTrue(torch.equal(h[:, 0], torch.arange(16).expand(2, 16)))
        z = initialize(y, v, 42, 3)
        self.assertTrue(torch.equal(z.sort(-1).values, torch.arange(16).expand_as(z)))
        r = {"init": 0, "X": [(1.0, 1, 0), (2.0, 2, 0)]}
        self.assertEqual(select(r, "X", 0.8), (0, 0))
        self.assertEqual(select(r, "X", 1.0), (1, 1))

    def test_assignment_and_score(self):
        from sbulm.warm16 import map_move
        from sbulm.budget_report import probabilities, stats

        p = torch.arange(16).roll(3)
        z, _ = map_move(torch.eye(16)[:, p][None], torch.arange(16)[None], None, None)
        self.assertTrue(torch.equal(z[0], p))
        q = probabilities(z[:, None, None])
        row, _ = stats(q, q, z[:, None], torch.ones_like(z[:, None], dtype=torch.bool))
        self.assertEqual(row["brier"], 0)
