import itertools
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import softmax
import torch
from sbulm.complex_field import (
    ap,
    lc,
    compile_field,
    atom,
    render,
    filters,
    log_density,
    infer,
    L,
    H,
)


class TestComplexField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.fn = compile_field(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        rng = np.random.default_rng(868)
        psf = np.zeros((L, L), complex)
        psf[0, :3] = [1, 0.4 + 0.2j, -0.25j]
        spec = rng.uniform(0.5, 2, (L, L))
        self.psf, self.spec = psf, spec
        self.iq = rng.normal(size=(1, H, L, L)) + 1j * rng.normal(size=(1, H, L, L))
        self.obs = (
            np.array([[[-1.2, 0], [0.4, 0.2]]]),
            np.zeros((1, 2, 2)),
            np.array([[2, 2]]),
            np.array([[[0, 0.5], [1.0, 1.4]]]),
            np.array([[[1] * 4, [1j] * 4]]),
            self.iq,
        )
        self.cfg = dict(
            alpha=0.8,
            psf=psf,
            spectrum=spec,
            mu=np.tile([1.2, 2.1], (H, 1)),
            var=np.tile([1.7, 0.3, 5.0, 0.65], (H, 1)),
            T=np.array([[0.9, 0.1], [0.12, 0.88]]),
            hazard=1.0 - 1e-12,
            model=lc.Joint(),
        )

    def test_matched_filter_and_cancellation(self):
        a, b = atom(self.psf, [0, 0]), atom(self.psf, [1, -1])
        q, k = filters(self.iq, self.psf, self.spec)
        z = self.iq[0, 0]
        self.assertAlmostEqual(
            log_density(z, a, self.spec) - log_density(z, 0, self.spec),
            2 * q[0, 0, 12, 12].real - k[0, 0].real,
        )
        self.assertAlmostEqual(
            np.vdot(np.fft.fft2(b), np.fft.fft2(a) / self.spec) / L**2, k[1, -1]
        )
        loc = np.array([[0.5, -1.0], [0.5, -1.0]])
        np.testing.assert_allclose(render(self.psf, loc, np.array([1j, -1j])), 0.0)
        np.testing.assert_allclose(
            render(self.psf, loc, np.array([1, 1])), 2 * atom(self.psf, loc[0])
        )

    def test_held_frame(self):
        a = infer(self.fn, self.obs, self.cfg, mask=1)
        self.iq[:, 1] = 1000j
        b = infer(self.fn, self.obs, self.cfg, mask=1)
        for k in a:
            np.testing.assert_allclose(a[k], b[k])

    def test_collapsed_sampler_against_dense_enumeration(self):
        # Nearly certain death after one weak frame if unlinked. All 14
        # covers are enumerated, including paths of the phase Markov chain.
        x, v, t, r, ref, iq = self.obs
        model = self.cfg["model"]
        init = np.array([0.63, 0.37])

        def initial(_):
            return torch.tensor(np.log(init / (1 - init))).reshape(1, 2, 1)

        model.initial.forward = initial
        prior = ap.geometry(x, v, t, r)[0]
        raw, paths = lc.probes(self.obs, 2)
        paths = paths[:, :, :, :1].copy()
        assigns = []
        weights = []
        for y in itertools.product(range(4), repeat=2):
            if y[0] == y[1] < 2:
                continue
            duration = [2 if j < 2 else 1 if j == 2 else 0 for j in y]
            mass = 0.0
            for c in itertools.product(
                *[list(itertools.product([0, 1], repeat=d)) for d in duration]
            ):
                ll = 0.0
                for i, u in enumerate(c):
                    if u:
                        ll += np.log([1 - init[i], init[i]][u[0]])
                    if len(u) > 1:
                        ll += np.log(self.cfg["T"][u])
                for h in range(2):
                    terms = []
                    if h == 0:
                        for i, j in enumerate(y):
                            if j < 3:
                                terms.append(
                                    (paths[0, i, j, 0, 0], c[i][0], ref[0, i, -1])
                                )
                    else:
                        for j in range(2):
                            i = y.index(j) if j in y else None
                            terms.append(
                                (
                                    r[0, j],
                                    0 if i is None else c[i][1],
                                    0 if i is None else ref[0, i, -1],
                                )
                            )
                    if not terms:
                        continue
                    a = (
                        np.stack(
                            [
                                np.fft.fft2(atom(self.psf, pos))
                                / (L * np.sqrt(self.spec))
                                for pos, _, _ in terms
                            ]
                        )
                        .reshape(len(terms), -1)
                        .T
                    )
                    mu = np.array(
                        [
                            phase * state * self.cfg["mu"][h, h]
                            for _, state, phase in terms
                        ]
                    )
                    v0 = np.array(
                        [self.cfg["var"][h, 2 * h + state] for _, state, _ in terms]
                    )
                    z = (np.fft.fft2(iq[0, h]) / (L * np.sqrt(self.spec))).ravel()
                    residual = z - a @ mu
                    mat = a * np.sqrt(v0)
                    B = np.eye(len(terms)) + mat.conj().T @ mat
                    g = mat.conj().T @ residual
                    ll += (
                        np.vdot(z, z).real
                        - np.vdot(residual, residual).real
                        + np.vdot(g, np.linalg.solve(B, g)).real
                        - np.linalg.slogdet(B)[1]
                    )
                mass += np.exp(ll)
            weights.append(np.log(mass) + prior[0, y[0]] + prior[1, y[1]])
            assigns.append(y)
        exact = (softmax(weights)[:, None, None] * np.eye(4)[assigns]).sum(0)
        with patch.object(lc, "probes", return_value=(raw, paths)):
            result = infer(self.fn, self.obs, self.cfg, burn=100, keep=16000, chains=2)
        np.testing.assert_allclose(result["p"][0], exact, atol=0.014)

    def test_field_generator(self):
        from sbulm.complex_field import generate

        loc = np.zeros((H, 2, 2))
        loc[:, 1, 0] = 0.5
        loc[-1, 0] = np.nan
        active = np.isfinite(loc[..., 0])
        rng = np.random.default_rng(746)
        q, g = generate(
            self.cfg, loc, np.array([1.0, -1.0]), active, np.zeros_like(active), rng
        )
        self.assertEqual(g[-1, 0], 0.0)
        noise = q - render(self.psf, loc, g)
        whitened = np.fft.fft2(noise) / (L * np.sqrt(self.spec))
        self.assertAlmostEqual(np.mean(abs(whitened) ** 2), 1.0, delta=0.06)
