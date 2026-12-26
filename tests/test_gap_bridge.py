import unittest
import numpy as np
from sbulm.gap_bridge import COMP, P, marks, twist, sample, gap_filter
from scipy.special import softmax


class GapTests(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(477)
        self.q = softmax(g.normal(size=(2, 6, 6, 6)), axis=-1)
        self.vis = np.array([[1, 0, 1, 1, 0, 0, 1], [0, 1, 0, 1, 0, 1, 0]], bool)
        self.phi = g.normal(size=(2, 7, 3))

    def test_product(self):
        for j in range(6):
            np.testing.assert_array_equal(P[COMP[:, j]], P[j][P])

    def test_no_marks(self):
        G = marks(self.phi, self.vis, 0)
        Q = twist(self.q, G, self.vis)
        np.testing.assert_allclose(
            Q, np.broadcast_to(self.q.transpose(1, 0, 2, 3)[:, :, :, None], Q.shape)
        )

    def test_conditioned(self):
        G = marks(self.phi, self.vis, 4)
        Q = twist(self.q, G, self.vis)
        np.testing.assert_allclose(Q.sum(-1), 1)
        p, w = sample(self.q, Q, G, self.vis, count=12000)
        np.testing.assert_allclose(w, 12000)
        np.testing.assert_allclose(
            p, gap_filter(self.q, self.phi, self.vis, 4), atol=0.02
        )

    def test_hidden_values(self):
        alter = self.phi.copy()
        alter[~self.vis] = 100
        np.testing.assert_allclose(
            marks(self.phi, self.vis, 4), marks(alter, self.vis, 4)
        )
