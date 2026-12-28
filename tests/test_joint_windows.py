import unittest
import torch
from sbulm.joint_windows import (
    patterns,
    swap_map,
    policy,
    accept,
    conditional,
    step,
    windows,
    PAIRS,
)


class Joint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.net = torch.nn.Linear(18, 1)
        self.par = [0.44, 0.125, 0.98, 7.9]

    @torch.no_grad()
    def test_detailed_balance(self):
        # Enumerate eight starting states, then rebuild the entire row each time.
        t = 12
        x = torch.randn(1, 4, t, 3, dtype=torch.double) * 0.09
        m = torch.rand(1, 4, t) > 0.2
        m[:, :, [0, -1]] = True
        w = torch.tensor([[[1, 1], [3, 4], [6, 2]]])
        pair = PAIRS[2:3]
        f = patterns(t, w[:, 1])
        q = []
        clock = []
        p = []
        for i in range(8):
            ids = swap_map(pair, f[:, :, i].T)
            u = x.gather(1, ids[..., None].expand_as(x))
            v = m.gather(1, ids)
            q.append(policy(u, v, w, self.net, "Joint")[0, 7])
            clock.append(policy(u, v, w, self.net, "Timing")[0, 7])
            p.append(
                conditional(
                    u[:, pair[0]].permute(2, 0, 1, 3),
                    v[:, pair[0]].permute(2, 0, 1),
                    torch.tensor([0.01], dtype=torch.double),
                    self.par,
                    f,
                )[0, torch.arange(8) ^ i]
            )
        q = torch.stack(q)
        self.assertGreater(float(q.std()), 1e-6)
        torch.testing.assert_close(
            torch.stack(clock).std().item(), 0.0, atol=1e-10, rtol=0.0
        )
        p = torch.stack(p)
        torch.testing.assert_close(p, p[:1].expand_as(p))
        i, j = torch.cartesian_prod(torch.arange(8), torch.arange(8)).T
        a = accept(q[i, None], q[j, None], torch.zeros_like(i)).reshape(8, 8)
        flux = p[0, :, None] * q[:, None] * p * a
        torch.testing.assert_close(flux, flux.T, atol=1e-13, rtol=1e-10)

    def test_anchor(self):
        y = torch.randn(2, 12, 8, 3) * 0.1
        vis = torch.ones(2, 12, 8, dtype=torch.bool)
        h = torch.arange(8).expand(2, 12, 3, 8).clone()
        gen = torch.Generator().manual_seed(74)
        for tag in ["Uniform", "Timing", "Joint"]:
            z, _ = step(y, vis, h, self.par, gen, tag, self.net)
            torch.testing.assert_close(z.sort(-1).values, h)
            torch.testing.assert_close(z[:, 0], h[:, 0])

    def test_support(self):
        for t in (12, 128):
            f = patterns(t, windows(t))
            self.assertFalse(f[0].any())
            self.assertTrue((f.diff(dim=0).sum(0).amax(1) == 3).all())
