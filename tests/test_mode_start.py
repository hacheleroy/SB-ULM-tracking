import unittest, torch
import numpy as np
from sbulm.mode_start import allocate, mix_weights, run, scenes, initialize
from sbulm.mode_report import summarize


class Modes(unittest.TestCase):
    def test_strata(self):
        a = allocate(np.ones(4) / 4, 12, 8)
        np.testing.assert_array_equal(a, allocate(np.ones(4) / 4, 12, 8))
        for row in a:
            np.testing.assert_equal(np.bincount(row), [3] * 4)

    def test_fit(self):
        y = torch.arange(16)[None]
        p = np.stack([np.roll(np.eye(16), i, axis=-1) for i in range(4)], 1)[None]
        w = mix_weights(p, y)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertGreater(w[0], 0.95)

    def test_correction(self):
        y, v, ids = scenes([[0.05, -0.2]], 64, 2, 8)
        h = initialize(y, v, 97)
        data = (y, v, ids[:, -1], h, [0.44, 0.125, 0.98, 8.0])
        trials, _ = run(data, 10, "Learned", np.ones(4) / 4, 4)
        self.assertEqual(len(trials), 4)
        for t, z in trials:
            s = summarize(z, ids[:, -1])
            self.assertTrue(0 <= s["brier"] <= 2)
            self.assertGreaterEqual(s["distinct"], 1)
