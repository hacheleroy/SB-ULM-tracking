import unittest, math
import numpy as np
from sbulm.interval_moves import exchange, segment


class Fixed:
    def __init__(self, x):
        self.x = x

    def random(self):
        return self.x


class Interval(unittest.TestCase):
    def test_involution(self):
        s = [2, 3, 4, 5, 6, 7, 8, 8]
        z = np.zeros((8, 9))
        z[0, 3] = -0.2
        z[4, 7] = -0.6
        # Both endpoints contribute to the MH ratio.
        self.assertFalse(exchange(z, s, 0, 1, 2, Fixed(math.exp(-0.8) + 0.001)))
        self.assertTrue(exchange(z, s, 0, 1, 2, Fixed(math.exp(-0.8) - 0.001)))
        self.assertEqual(s, [3, 2, 4, 5, 7, 6, 8, 8])
        self.assertTrue(exchange(z, s, 0, 1, 2, Fixed(0.999)))
        self.assertEqual(s, [2, 3, 4, 5, 6, 7, 8, 8])
        z[0, 3] = -np.inf
        self.assertFalse(exchange(z, s, 0, 1, 2, Fixed(0)))

    def test_overlap(self):
        self.assertIsNone(segment([1, 2, 3, 4], 0, 1, 2))
        self.assertIsNone(segment([2, 3, 4, 4], 0, 1, 1))

    def test_one_stop(self):
        z = np.zeros((7, 8))
        s = [2, 3, 4, 5, 6, 7, 7]
        for _ in range(2):
            self.assertTrue(exchange(z, s, 0, 1, 2, Fixed(0.5)))
        self.assertEqual(s, [2, 3, 4, 5, 6, 7, 7])

    def test_sweep_uses_fixed_paths(self):
        from sbulm.interval_moves import sweep

        backbone = [2, 3, 4, 5, 6, 7, 8, 8]
        s = backbone.copy()
        z = np.zeros((8, 9))
        self.assertEqual(sweep(z, s, backbone, 0, 1, 3, Fixed(0.6)), 3)
        self.assertEqual(s, [3, 2, 5, 4, 7, 6, 8, 8])
        self.assertEqual(sweep(z, s, backbone, 0, 1, 3, Fixed(0.1)), 3)
        self.assertEqual(s, backbone)
