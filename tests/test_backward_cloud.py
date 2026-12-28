import unittest
import torch
from sbulm.backward_cloud import overlap, cloud, draw, ab, tr, K

PAR = [0.44, 0.125, 0.98, 8.0]


class Smoother(unittest.TestCase):
    def test_exact_suffix(self):
        # Refilter a common suffix from each of four distinct prefix states.
        gen = torch.Generator().manual_seed(74)
        y = torch.randn(7, 1, 4, 3, 3, dtype=torch.double, generator=gen) * 0.2
        y[3:] = y[3:, :, :1].clone()
        v = torch.ones(y.shape[:-1], dtype=torch.bool)
        v[2, 0, 1, 2] = False
        v[3:5, :, :, 0] = False
        R = y.new_full((1, 4, 1), 0.012)
        left = ab.initial(y[0], PAR[0])
        forward = ab.dynamics(PAR)
        for t in range(3):
            left = ab.predict(ab.observe(left, y[t], v[t], R)[0], forward)
        for end in [4, 7]:
            ok = v.clone()
            ok[end - 1] = True
            state = left
            ref = 0.0
            for t in range(3, end):
                L, _ = tr.edges(
                    tuple(q[0] for q in state),
                    y[t, 0],
                    ok[t, 0],
                    0 * y[t, 0],
                    R[0],
                    PAR,
                    t == end - 1,
                )
                ref += L.diagonal(dim1=1, dim2=2).sum(1)
                state = ab.predict(ab.observe(state, y[t], ok[t], R)[0], forward)
            right = ab.initial(y[0, :, :1], PAR[0])
            for t in range(end - 1, 2, -1):
                if t < end - 1:
                    right = ab.predict(right, ab.dynamics(PAR, True))
                right = ab.observe(right, y[t, :, :1], ok[t, :, :1], R[:, :1])[0]
            z = overlap(left, right, PAR, end == 4)[0, :, 0]
            torch.testing.assert_close(z - z[0], ref - ref[0], atol=1e-8, rtol=1e-8)

    def test_trace_and_permutation(self):
        y = torch.randn(
            2, 7, 3, 3, dtype=torch.double, generator=torch.Generator().manual_seed(10)
        )
        v = torch.ones(y.shape[:-1], dtype=torch.bool)
        v[:, 2:4, 1:] = False
        bank = cloud(y, v, PAR, None, 37, False)
        h, w, _ = tr.generate(y, v, PAR, None, 37)
        torch.testing.assert_close(bank[1], w)
        start = tr.resample_path(h, w, torch.Generator().manual_seed(13))
        for mode in [False, True]:
            z, l = draw(y, v, PAR, bank, 13, mode)
            if not mode:
                torch.testing.assert_close(start, z)
            torch.testing.assert_close(z[:, -1], start[:, -1])
            torch.testing.assert_close(z.sort(-1).values, torch.arange(3).expand_as(z))
            self.assertTrue(((1 <= l) & (l <= K)).all())
