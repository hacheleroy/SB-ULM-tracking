import unittest
from sbulm.path_average import *


class Recycle(unittest.TestCase):
    def test_intermediate_movies(self):
        # Directly rebuild the intermediate, anchored movie after every cut.
        g = torch.Generator().manual_seed(317)
        n, t, k = 8, 10, 3
        h0 = torch.rand(t, k, n, generator=g).argsort(-1)
        h0[0] = torch.arange(n)
        for reverse in [False, True]:
            src = h0.flip(0) if reverse else h0
            rec = Record([0.15, 4, 6])
            curr = torch.arange(n).expand(k, n)
            fixed = [src[0]]
            total = torch.zeros(t, k, n, n, dtype=torch.double)
            for s in range(1, t):
                m = torch.randn(k, n, n, generator=g, dtype=torch.double)
                curr, _ = rec(m, curr, g, None)
                future = curr.expand_as(src[s:]).gather(2, src[s:])
                raw = torch.cat([torch.stack(fixed), future])
                fixed.append(raw[s])
                if reverse:
                    raw = raw.flip(0)
                    raw = raw[0].argsort(-1).expand_as(raw).gather(2, raw)
                cut = t - s if reverse else s
                total[cut:] += torch.nn.functional.one_hot(raw[cut:], n).double()
            actual = aggregate(h0[None], raw[None], rec, reverse, False)
            torch.testing.assert_close(
                actual[0, 1:], total[1:].mean(1) / torch.arange(1, t)[:, None, None]
            )
            rec.maps = [
                torch.nn.functional.one_hot(v, n).transpose(-1, -2).double()
                for v in rec.draws
            ]
            torch.testing.assert_close(
                actual, aggregate(h0[None], raw[None], rec, reverse, True)
            )

    def test_conditional_rows(self):
        from sbulm.marginal_time import exact

        g = torch.Generator().manual_seed(99)
        m = torch.randn(5, 4, 4, generator=g, dtype=torch.double)
        h = torch.rand(5, 4, generator=g).argsort(-1)
        rec = Record([1.0, 0, 0])
        rec(m, h, g, None)
        torch.testing.assert_close(
            rec.maps[0], exact(m.gather(1, h.argsort(1)[..., None].expand_as(m)))
        )


class FrozenTest(unittest.TestCase):
    def test_fixed(self):
        from sbulm.path_average import Frozen

        g = torch.Generator().manual_seed(74)
        m = torch.randn(3, 4, 4, dtype=torch.double, generator=g)
        h = torch.arange(4).expand(3, 4)
        rec = Frozen([0.15, 4, 6])
        actual, n = rec(m, h, g, None)
        self.assertEqual(n, 0)
        torch.testing.assert_close(h, actual)
        from sbulm.marginal_time import exact

        torch.testing.assert_close(rec.maps[0], exact(m))
