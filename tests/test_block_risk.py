import unittest
from sbulm.block_risk import *


class Block(unittest.TestCase):
    def test_exact_orbit(self):
        g = torch.Generator().manual_seed(7)
        m = torch.randn(24, 4, 4, dtype=torch.double, generator=g)
        groups = partition(24, 4, None, g)
        new, rb = update(m, BANK, groups, g, True)
        torch.testing.assert_close(rb, mt.exact(m))
        torch.testing.assert_close(new.sort(1).values, torch.arange(4).expand_as(new))

    def test_invariant_partition(self):
        g = torch.Generator().manual_seed(11)
        m = torch.randn(7, 16, 16, generator=g, dtype=torch.double)
        rule = [0.15, 4, 6]
        a = graph(m, rule)
        torch.testing.assert_close(a, graph(m.flip(1), rule))
        groups = partition(7, 16, a, g)
        torch.testing.assert_close(
            groups.flatten(1).sort(1).values, torch.arange(16).expand(7, 16)
        )
        new, p = update(m, torch.arange(16).expand(7, 16), groups, g, True)
        for dim in [1, 2]:
            torch.testing.assert_close(p.sum(dim), torch.ones_like(p[:, 0]))
        torch.testing.assert_close(
            new.gather(1, groups.flatten(1)).reshape_as(groups).sort(2).values,
            groups.sort(2).values,
        )

    def test_exact_detailed_balance(self):
        g = torch.Generator().manual_seed(73)
        m = torch.randn(1, 4, 4, generator=g, dtype=torch.double)
        pi = (m.transpose(1, 2).flatten(1) @ ONE.T).softmax(1)[0]
        groups = torch.arange(4).expand(24, 1, 4)
        rows = BANK[:, None, :]
        a = m[0, rows[:, :, None, :], groups[:, :, :, None]].flatten(-2) @ ONE.T
        idx = (
            (rows[:, 0][:, BANK][:, :, None] == BANK[None, None])
            .all(-1)
            .long()
            .argmax(-1)
        )
        flow = pi[:, None] * torch.zeros_like(a[:, 0]).scatter(
            1, idx, a[:, 0].softmax(1)
        )
        torch.testing.assert_close(flow, flow.T)
