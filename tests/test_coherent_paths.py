import itertools, tempfile, unittest
import numpy as np
from scipy.special import softmax
from sbulm.coherent_paths import table, with_iq, crossings
from sbulm.sequence_bridge import sample, compile_draw


class Coherent(unittest.TestCase):
    def test_exact_phase(self):
        # Both bubbles disappear. Under identical motion evidence, the
        # first and last observed phase across the gap decide the switch.
        p = np.array([1.5, -0.6, 0.18, 0.9, 12.0])
        y = np.zeros((5, 2, 2))
        y[:, 1, 0] = 1e-10
        y[2] = np.nan
        phase = np.array(
            [[0, 1.0], [0.1, 1.2], [np.nan, np.nan], [1.3, 0.2], [1.4, 0.15]]
        )
        par = np.array([[0.0, 2.0], [0.0, 1.5], [0.0, 1.0], [0.0, 0.5]])
        L = table(y, phase, par)
        with tempfile.TemporaryDirectory() as d:
            f = compile_draw(d)
            _, _, x = sample(
                with_iq(f, L, d), y, p, 728, chains=2, burn=1, keep=8000, thin=1
            )
        v = phase[[0, 1, 3, 4]]
        choices = np.array([[0, *h] for h in itertools.product(range(2), repeat=3)])
        ll = np.zeros(len(choices))
        for b in (0, 1):
            z = v[np.arange(4), choices ^ b]
            ll += np.cos(np.diff(z, axis=1)) @ [2.0, 1.5, 2.0]
        ids = x.reshape(-1, 5, 2)[:, [1, 3, 4], 0] @ [4, 2, 1]
        self.assertLess(
            abs(np.bincount(ids, minlength=8) / len(ids) - softmax(ll)).sum(), 0.05
        )

    def test_neutral(self):
        y = np.random.default_rng(59).normal(size=(9, 4, 2))
        y[3:5, 1] = np.nan
        p = np.array([1.5, -0.6, 0.18, 0.9, 12.0])
        with tempfile.TemporaryDirectory() as d:
            f = compile_draw(d)
            a = sample(f, y, p, 7, 2, 5, 5)
            b = sample(with_iq(f, np.zeros((8, 2, 4, 4)), d), y, p, 7, 2, 5, 5)
        np.testing.assert_array_equal(a[2], b[2])

    def test_crossing(self):
        y = np.zeros((7, 2, 2))
        y[:, 1, 0] = [0.1, -0.1, 0.1, 0.1, -0.1, -0.1, -0.1]
        ids = np.tile(np.arange(2), (7, 1))
        m = np.zeros_like(ids, bool)
        m[5, 1] = True
        a, b = crossings(y, ids, m)
        np.testing.assert_array_equal(a[-1], [2, 2])
        np.testing.assert_array_equal(b[-1], [0, 1])
