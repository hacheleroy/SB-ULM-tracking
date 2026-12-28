import itertools, unittest
import torch
from sbulm.marginal_time import exact, walk, OLD


class Marginals(unittest.TestCase):
    def test_enumerated(self):
        for n in [3, 5, 7]:
            m = (
                torch.randn(
                    (5, n, n),
                    generator=torch.Generator().manual_seed(19),
                    dtype=torch.double,
                )
                * 5
            )
            a = (
                torch.nn.functional.one_hot(
                    torch.tensor(list(itertools.permutations(range(n)))), n
                )
                .transpose(1, 2)
                .double()
            )
            z = torch.einsum("bij,kij->bk", m, a).softmax(1)
            torch.testing.assert_close(
                exact(m), torch.einsum("bk,kij->bij", z, a), atol=1e-12, rtol=1e-12
            )

    def test_occupation(self):
        m = torch.zeros(8, 5, 5, dtype=torch.double)
        p, n = walk(m, OLD, 92, 2000)
        self.assertEqual(n, 2000)
        torch.testing.assert_close(p.sum(2), torch.ones_like(p.sum(2)))
        self.assertLess(float((p.mean(0) - 0.2).abs().max()), 0.035)
