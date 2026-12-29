import unittest
import torch
import numpy as np
from sbulm.blind_iq import sinkhorn, decompose, sample, Model, score


class Blind(unittest.TestCase):
    def test_decomposition(self):
        for n in (2, 6, 16):
            p = sinkhorn(torch.randn(3, n, n) * 6).numpy()
            w, j = decompose(p[0])
            self.assertLessEqual(len(w), n * n)
            np.testing.assert_allclose(
                np.einsum("k,kij->ij", w, np.eye(n)[j]), p[0], atol=2e-5
            )
            paths = sample(p, 128, np.random.default_rng(4))
            self.assertTrue((np.sort(paths, axis=2) == np.arange(n)).all())

    def test_no_annotations(self):
        y = torch.randn(3, 32, 16, 16, dtype=torch.cfloat)
        net = Model()
        prob, p = net(y)
        torch.testing.assert_close(prob.sum(1), torch.ones(3))
        for i, (x, m) in enumerate(p):
            self.assertEqual(len(m[0]), 2 + prob[i].argmax().item())
            self.assertEqual(x.shape, (4, len(m[0]), 8, 2))
            torch.testing.assert_close(
                m.sum(-2), torch.ones_like(m.sum(-2)), atol=2e-6, rtol=0
            )

    def test_penalize_missed_tracks(self):
        x = torch.randn(4, 3, 8, 2)
        ids = torch.arange(3).expand(4, 3)
        r = score(x[:, :2], torch.eye(2).expand(3, 2, 2), x, ids)
        self.assertAlmostEqual(r["f1"], 0.8)
