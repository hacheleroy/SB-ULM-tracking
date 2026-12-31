import shutil
import tempfile
import unittest
import numpy as np
import torch
from sbulm import crowded_paths as old, expanded_generator as gen
from sbulm.expanded_study import independent, evaluate
from sbulm.frontier import contract
from sbulm.local_pairs import compile_pairs, sample


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fn = compile_pairs(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exact_in_one_block(self):
        p = np.arange(8)[None, :, None].repeat(2, 0)
        p[0, 2:] = 1
        b = old.conflicts(p)
        _, q, _ = contract(b, np.ones((2, 8)) / 8)
        for mode in [1, 2]:
            a, steps, _, pairs = sample(self.fn, b, mode, [1, 0, 1], 7, 1, 3)
            self.assertEqual((steps, pairs), (3, 1))
            np.testing.assert_allclose(a, q, atol=1e-14)

    def test_mixed_and_singles(self):
        rng = np.random.default_rng(137)
        p = rng.integers(0, 9, (7, 8, 3))
        p[:, 0] = 0
        b = old.conflicts(p)
        _, q, _ = contract(b, np.ones((7, 8)) / 8)
        for mode, v in [(0, [0] * 3), (2, [0, 0, 100]), (2, [0, 0, 1])]:
            a, _, _, pairs = sample(self.fn, b, mode, v, 75, 1, 45000)
            self.assertEqual(pairs, 3 if v[-1] == 1 else 0)
            np.testing.assert_allclose(a, q, atol=0.012)
            np.testing.assert_allclose(a.sum(1), 1)

    def test_zero_conflicts(self):
        b = np.zeros((32, 8, 32), np.uint16)
        a, _, _, pairs = sample(self.fn, b, 2, [0, 0, -1], 4, 1, 10)
        self.assertEqual(pairs, 0)
        np.testing.assert_allclose(a, 0.125)


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.tiles = np.zeros((64, 96, 25, 25), dtype=np.complex64)
        self.psf = np.zeros((9, 9))
        self.psf[4, 4] = 1

    def test_unchanged_injections(self):
        def args():
            return self.tiles, self.psf, 16, 2, np.random.default_rng(38), 21

        seeds, f, obs, y = gen.inject(*args())
        xy, iq, pts, t = old.inject(*args())
        np.testing.assert_array_equal(seeds, xy)
        np.testing.assert_array_equal(iq, f[3][tuple(np.rint(seeds).astype(int).T)])
        np.testing.assert_array_equal(y[:, -1], t)
        for a, b in zip(obs, pts):
            for u, v in zip(a, b):
                np.testing.assert_array_equal(u, v)

    def test_phase_invariance(self):
        xy, f, obs, y = gen.inject(
            self.tiles, self.psf, 48, 6, np.random.default_rng(139), 21, 0.16
        )
        x, d = gen.encode(xy, f, obs, 32)
        z, _ = gen.encode(xy, 1j * f, [(a, 1j * b) for a, b in obs], 32)
        np.testing.assert_allclose(x, z, atol=1e-6)
        self.assertEqual(x.shape, (48, 65, 96))
        a, *other = gen.training_row(x, d, y, np.ones(len(y), bool))
        net = gen.network()
        loss = gen.loss(
            net(torch.from_numpy(a)), *[torch.from_numpy(i) for i in other], 1
        )
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_no_peaks(self):
        seeds = np.array([[25.0, 25.0]])
        obs = [(np.zeros((0, 2)), np.zeros(0, complex))] * 12
        f = np.zeros((12, 50, 50), complex)
        law = gen.predict(gen.network(), gen.encode(seeds, f, obs, 16))
        np.testing.assert_array_equal(independent(law), [[1.0]])
        score = evaluate(law, np.array([0]), np.array([False]), 3)
        self.assertEqual(score["brier"], 0.0)

    def test_compatible_conditioning(self):
        p = np.array([[[[0.7, 0.0, 0.0]]], [[[0.5, 0.0, 0.0]]]])
        law = (np.ones((2, 1)), np.ones_like(p, int), p)
        np.testing.assert_allclose(independent(law), [[0.3, 0.7], [0.5, 0.5]])
        x = gen.simulate(law, np.random.default_rng(138), 7000, 100)
        np.testing.assert_allclose(x[:, 1], [0.35 / 0.65, 0.15 / 0.65], atol=0.025)

    def test_arc_bank(self):
        v = gen.grid(32)
        np.testing.assert_allclose(gen.offsets(v, 0, 0.12), 0)
        paths = gen.offsets(v, 8, 0.12)
        self.assertEqual(paths.shape, (193, 2))
        np.testing.assert_allclose(paths[:65], gen.offsets(v, 8, 0))
        np.testing.assert_allclose(
            np.linalg.norm(paths[65:129], axis=1), np.linalg.norm(paths[129:], axis=1)
        )
        np.testing.assert_allclose(
            paths[65:129] + paths[129:], 2 * np.sin(0.96) * v[1:] / 0.12, atol=1e-12
        )
        np.testing.assert_allclose(gen.offsets(gen.grid(96), 8, 0).shape, paths.shape)

    def test_velocity_grid(self):
        np.testing.assert_allclose(gen.grid(16), old.velocities())
        np.testing.assert_allclose(gen.grid(32)[1::2], gen.grid(16)[1:])
