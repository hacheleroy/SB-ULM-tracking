import unittest
import numpy as np
import torch
from sbulm import (
    elevation_paths as ep,
    rca_pair as rc,
    matrix_events as me,
    path_decoder as pd,
    measured_crossings as mc,
)


class AcousticPaths(unittest.TestCase):
    def test_complex_likelihood(self):
        rng = np.random.default_rng(2)
        h = rng.normal(size=(4, 3, 4, 2)) + 1j * rng.normal(size=(4, 3, 4, 2))
        y = rng.normal(size=(2, 3, 4)) + 1j * rng.normal(size=(2, 3, 4))
        scores = ep.likelihood(h, y)
        for j in range(len(h)):
            val = 0
            for a, b in zip(h[j], y[0]):
                c = ep.SNR * a @ a.conj().T + np.eye(4)
                val -= np.linalg.slogdet(c)[1] + np.vdot(b, np.linalg.solve(c, b)).real
            self.assertAlmostEqual(val, scores[0, j])

    def test_label_swap(self):
        rng = np.random.default_rng(22)
        h = rng.normal(size=(4, 3, 4, 2))
        y = rng.normal(size=(2, 3, 4))
        np.testing.assert_allclose(
            ep.likelihood(h, y), ep.likelihood(h[..., ::-1], 1j * y)
        )

    def test_disconnected_rca(self):
        y, k = ep.dictionary()
        h = rc.lines(ep.lateral(k), y, 0.76)
        a = rc.paired(h, 0.0)
        cov = a @ a.conj().swapaxes(-2, -1)
        np.testing.assert_allclose(cov[::2], cov[1::2], atol=1e-12)
        a = rc.paired(h, 1.0)
        cov = a @ a.conj().swapaxes(-2, -1)
        self.assertGreater(abs(cov[::2] - cov[1::2]).max(), 0.01)

    def test_ramps_at_broadside(self):
        x = np.ones((9, 3, 2))
        e = np.array([[-3.0, 4.0, 0.0], [5.0, -1.0, 0.0]])
        z = mc.ramps(np.tile([0.0, 0.0, 78.0], (9, 1)), e, 0.76, x, x)
        h = ep.response(e, 0.76, x, x, np.array([0, 1]))
        np.testing.assert_allclose(z.swapaxes(-1, -2) / np.sqrt(2), h)

    def test_simultaneous_band(self):
        y = np.zeros((2, 3, 2))
        y[1] = 1
        s, scale = ep.envelope(np.eye(2), y, y)
        np.testing.assert_allclose(scale, 0.3)
        np.testing.assert_allclose(s, 0)

    def test_heldout_independence(self):
        rng = np.random.default_rng(10)
        e = rng.uniform(-0.008, 0.008, (256, 3))
        e[:, 2] = 0
        h = me.manifold(np.array([0.0, 0.0, 0.075]), e, 0.00076)
        train = me.split(e)
        u = h[63, :, None] * np.exp(1j * np.arange(16))[None, :]
        orig = me.fit(u, h, train)
        u[~train] *= -1
        changed = me.fit(u, h, train)
        for col in ("rank", "quality", "second", "elev_mm"):
            self.assertAlmostEqual(orig[col], changed[col])
        self.assertLess(orig["errors"]["free"], 1e-10)
        self.assertGreater(changed["errors"]["free"], 3)

    def test_single_velocity_loss(self):
        out = torch.zeros(2, 4, 13)
        y = torch.ones(2, 12)
        lp = torch.zeros(2, 4, 12)
        self.assertAlmostEqual(float(pd.loss(out, y, lp, y)), 12 * np.log(2), places=5)

    def test_path_exclusivity_and_common_phase(self):
        t = np.repeat(np.arange(12), 3)
        a = np.arange(36)
        xy = np.stack((a // 3, a % 3), -1)
        iq = np.exp(0.15j * a)
        x, d, slots = pd.candidates((t, xy, iq), a)
        other = pd.candidates((t, xy, iq * 1j), a)[0]
        np.testing.assert_allclose(x, other, atol=1e-6)
        par = pd.predict(pd.model(6), 6, x)
        draws = pd.sample(t, par, d, slots, 129, 0, 32)
        for path in draws:
            j = path[path >= 0]
            self.assertTrue(np.all(t[j] > t[path >= 0]))
            self.assertEqual(len(j), len(np.unique(j)))

    def test_strict_paths(self):
        t = np.arange(12)
        ids = np.ones(12, int)
        ids[1] = 2
        q = np.arange(1, 13)[None, :]
        q[0, -1] = -1
        row = pd.score(t, ids, q)
        self.assertEqual(row[1, 3] - row[1, 4], 1)
        self.assertTrue(np.all(row[:, 4] <= row[:, 3]))

    def test_equal_channels(self):
        x, y = np.meshgrid(np.arange(16), np.arange(16))
        e = np.column_stack([x.ravel() - 7.5, y.ravel() - 7.5])
        for k in ("strips_x", "strips_y", "matrix"):
            np.testing.assert_array_equal(
                np.bincount(ep.partitions(e, k)), np.repeat(32, 8)
            )
