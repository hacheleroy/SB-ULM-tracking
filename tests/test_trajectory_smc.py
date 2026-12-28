import unittest
from itertools import permutations
import torch
from sbulm.trajectory_smc import ab, edges, logq, generate, crossing
from sbulm.multi_time import logscore

PAR = [0.44, 0.125, 0.98, 8.0]


class Sampling(unittest.TestCase):
    def test_importance(self):
        order = torch.tensor(list(permutations(range(3))))
        rng = torch.Generator().manual_seed(7)
        z = torch.randn(1, 3, 3, dtype=torch.double, generator=rng).expand(6, -1, -1)
        log = logq(z, order)
        self.assertAlmostEqual(log.exp().sum().item(), 1.0)
        ll = torch.randn(3, 3, dtype=torch.double, generator=rng)
        target = ll[torch.arange(3), order].sum(1)
        ratio = (target - log).exp()
        torch.testing.assert_close(log.exp() * ratio, target.exp())

    def test_joint_density_with_gaps(self):
        rng = torch.Generator().manual_seed(3)
        y = torch.randn(2, 7, 3, 3, dtype=torch.double, generator=rng)
        v = torch.ones(2, 7, 3, dtype=torch.bool)
        v[:, 2:4, 1:] = False
        R = y.new_tensor([[0.01], [0.02]])
        st, ll = ab.observe(ab.initial(y[:, 0], PAR[0]), y[:, 0], v[:, 0], R)
        total = ll.sum(1)
        for t in range(1, 7):
            st = ab.predict(st, ab.dynamics(PAR))
            L, _ = edges(st, y[:, t], v[:, t], y[:, t] * 0, R, PAR, t == 6)
            total += L.diagonal(dim1=1, dim2=2).sum(1)
            st, _ = ab.observe(st, y[:, t], v[:, t], R)
        torch.testing.assert_close(
            total, logscore(y.transpose(0, 1), v.transpose(0, 1), R, PAR)
        )
        h, w, _ = generate(y, v, PAR, None, 7, k=6)
        torch.testing.assert_close(h.sort(-1).values, torch.arange(3).expand_as(h))
        torch.testing.assert_close(w.sum(1), y.new_ones(2))

    def test_exact_crossing(self):
        out = crossing(PAR, None, 4)
        self.assertAlmostEqual(sum(out["exact"]), 1)
        self.assertGreater(out["effective"], 1)
        self.assertTrue(0 < out["SMC"]["covered"] <= 1)
