import unittest
import torch
import numpy as np
from sbulm.set_iq_bridge import Bridge, scenes, distribution, compose, draw, target


class SetBridge(unittest.TestCase):
    def test_mass_and_sampling(self):
        for n in (2, 4, 6):
            e = torch.randn(3, 3, n, n)
            _, p = distribution(e)
            z = compose(p)
            torch.testing.assert_close(z.sum(-1), torch.ones(3, n))
            torch.testing.assert_close(z.sum(-2), torch.ones(3, n))
            sample = draw(e, 5)
            self.assertTrue((sample.sort(-1).values == torch.arange(n)).all())

    def test_relabeling(self):
        ids = torch.tensor([[[2, 0, 1], [1, 0, 2], [0, 2, 1]]])
        m = target(ids)
        torch.testing.assert_close(compose(m), target(ids[:, [0, -1]])[:, 0])
        torch.testing.assert_close(draw(100 * m, 1)[0, :, 2], compose(m).argmax(-1))

    def test_visibility_and_images(self):
        pool = [np.ones(8, complex)]
        a, x, v, i = scenes(pool, 3, 4, 5)
        b, y, w, j = scenes(pool, 3, 4, 5, False)
        self.assertTrue(w.all() and (~v).any())
        self.assertTrue(torch.equal(x, y) and torch.equal(i, j))
        self.assertTrue(torch.equal(a[v.all(2)], b[v.all(2)]))
        net = Bridge()
        for a1, b1 in zip(net(a, 3), net(1j * a, 3)):
            torch.testing.assert_close(a1, b1)
