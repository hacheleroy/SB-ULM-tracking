import unittest
from itertools import permutations
import torch
from sbulm.association_bridge import (
    align,
    initial,
    dynamics,
    predict,
    observe,
    joins,
    proposal,
    sweep,
    sample_noise,
)

P = [0.44, 0.125, 0.98, 7.0]
R = 0.13**2


def joint(y, m):
    st = initial(y[0], P[0])
    total = 0.0
    for t, (z, ok) in enumerate(zip(y, m)):
        pred = predict(st, dynamics(P))
        st, ll = observe(pred, z, ok, R)
        total += ll.sum()
        if t:
            concentration = P[3] / pred[-1]
            phase = (
                concentration * ((pred[-2] - z[..., 2]).cos() - 1)
                - torch.special.i0e(concentration).log()
            )
            total += phase[ok].sum()
            if t < len(y) - 1:
                prob = torch.where(m[t - 1], 0.92, 0.45).double()
                total += torch.where(ok, prob, 1 - prob).log().sum()
    return total


class Bridge(unittest.TestCase):
    def setUp(self):
        self.y = (
            torch.randn(
                6,
                1,
                3,
                3,
                dtype=torch.float64,
                generator=torch.Generator().manual_seed(416),
            )
            * 0.08
        )
        self.m = torch.ones(6, 1, 3, dtype=torch.bool)
        self.m[1:3, 0, 1] = False
        self.m[3:5, 0, 0] = False

    def test_exact_conditional(self):
        for rev in [False, True]:
            y, m = (x.flip(0) if rev else x for x in (self.y, self.m))
            for t in range(1, len(y)):
                left = right = initial(y[0], P[0])
                for i in range(t):
                    left, _ = observe(predict(left, dynamics(P, rev)), y[i], m[i], R)
                for i in reversed(range(t, len(y))):
                    right, _ = observe(
                        predict(right, dynamics(P, not rev)), y[i], m[i], R
                    )
                cost = joins(
                    predict(left, dynamics(P, rev)),
                    right,
                    P,
                    t == (1 if rev else len(y) - 1),
                )
                exact = []
                scores = []
                for p in permutations(range(3)):
                    a, b = y.clone(), m.clone()
                    a[t:] = y[t:, :, list(p)]
                    b[t:] = m[t:, :, list(p)]
                    exact.append(joint(a.flip(0), b.flip(0)) if rev else joint(a, b))
                    scores.append(cost[0, range(3), list(p)].sum())
                a, b = torch.stack(exact), torch.stack(scores)
                torch.testing.assert_close(a - a[0], b - b[0], atol=1e-8, rtol=1e-8)

    def test_detailed_balance(self):
        perms = list(permutations(range(3)))
        pi = torch.tensor(perms)
        logp = self.y[0].expand(6, -1, -1) * 20
        rates, z = proposal(logp, pi)
        target = (
            logp.gather(1, pi[:, :, None].expand_as(logp))
            .diagonal(dim1=1, dim2=2)
            .sum(-1)
            .softmax(0)
        )
        K = torch.zeros(6, 6, dtype=logp.dtype)
        for k, p in enumerate(perms):
            for h, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
                q = list(p)
                q[i], q[j] = q[j], q[i]
                l = perms.index(tuple(q))
                K[k, l] = rates[k, h] / max(z[k], z[l])
            K[k, k] = 1 - K[k].sum()
        torch.testing.assert_close(target @ K, target)
        self.assertTrue((K >= 0).all())

    def test_bijections(self):
        h = torch.arange(3).expand(1, 6, 16, 3)
        g = torch.Generator().manual_seed(55)
        for reverse in [False, True]:
            h, _ = sweep(
                self.y.transpose(0, 1), self.m.transpose(0, 1), h, P, g, reverse
            )
            self.assertTrue((h.sort(-1).values == torch.arange(3)).all())
            self.assertTrue((h[:, 0] == torch.arange(3)).all())

    def test_noise(self):
        g = torch.Generator().manual_seed(166)
        R0 = sample_noise(self.y, self.m, P, g)
        self.assertEqual(R0.shape, (1, 1))
        self.assertIn(float(R0.sqrt()), [0.065, 0.0975, 0.13])
