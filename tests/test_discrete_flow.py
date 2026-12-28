import itertools, unittest
import torch
from sbulm.discrete_flow import path, targets, mt, balance, score, transition


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(501)
        self.m = torch.randn((1, 4, 4), generator=self.rng, dtype=torch.double)
        self.states = torch.tensor(list(itertools.permutations(range(4))))

    def test_exact_balance(self):
        # Exhaust the complete 24 x 24 transition for a fixed order.
        n = len(self.states)
        x = self.states.repeat_interleave(n, 0)
        y = self.states.repeat(n, 1)
        m = self.m.expand(len(x), -1, -1)
        order = torch.tensor([1, 0, 3, 2]).expand_as(x)
        net = torch.nn.Linear(5, 1)
        with torch.no_grad():
            net.weight.fill_(0.25)
        end, lq = path(balance(m), x, order, net, end=y)
        self.assertTrue(torch.equal(y, end))
        q = lq.view(n, n)
        torch.testing.assert_close(q.exp().sum(1), torch.ones(n, dtype=torch.double))
        logpi = score(self.m.expand(n, -1, -1), self.states).log_softmax(0)
        delta = logpi[None] - logpi[:, None] + q.T - q
        flux = (logpi[:, None] + q + delta.clamp_max(0)).exp()
        torch.testing.assert_close(flux, flux.T)
        kernel = flux / logpi.exp()[:, None]
        kernel += torch.diag(1 - kernel.sum(1))
        torch.testing.assert_close(logpi.exp() @ kernel, logpi.exp())

    def test_posterior_teacher(self):
        x = targets(self.m, 30000, self.rng)[0]
        self.assertTrue(torch.equal(x.sort(1).values, torch.arange(4).expand_as(x)))
        p = torch.nn.functional.one_hot(x, 4).double().mean(0).T
        torch.testing.assert_close(p, mt.exact(self.m)[0], atol=0.013, rtol=0)

    def test_equivariance(self):
        a = balance(self.m)
        p = torch.tensor([1, 2, 3, 0])
        x, y = self.states[:1], self.states[-1:]
        order = self.states[9:10]
        net = torch.nn.Linear(5, 1)
        f = path(a, x, order, net, end=y)[1]
        r = path(a[:, p], p.argsort()[x], order, net, end=p.argsort()[y])[1]
        torch.testing.assert_close(f, r)
