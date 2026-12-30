import tempfile
import unittest
import numpy as np
import torch
from sbulm import proposal_risk as pr


class ProposalRiskTests(unittest.TestCase):
    def test_finite_risk(self):
        rng = np.random.default_rng(107)
        p = rng.dirichlet(np.ones(10), size=(15, 8))
        copies = rng.dirichlet(np.ones(10), size=(15, 5, 8))
        y = rng.integers(0, 10, (15, 8))
        z = pr.risk_audit(p, copies, y)

        def risk(w):
            u = (1 - w) * p[:, None] + w * copies
            return ((u - np.eye(10)[y][:, None]) ** 2).sum(-1).mean()

        self.assertAlmostEqual(z["optimum"], risk(z["best"]))
        self.assertLessEqual(
            z["optimum"], min(risk(v) for v in np.linspace(0, 1, 101)) + 1.0e-12
        )
        delta = copies - p[:, None]
        cross = np.mean(
            [
                (delta[:, a] * delta[:, b]).sum(-1).mean()
                for a in range(5)
                for b in range(a)
            ]
        )
        self.assertAlmostEqual(z["mean_square"], cross)

    def test_ess_is_not_sufficient(self):
        d = pr.identical_ess()["16"]
        self.assertEqual(d["0.35"]["ess"], d["0.75"]["ess"])
        self.assertEqual(d["0.35"]["weight"], 0)
        self.assertGreater(d["0.75"]["weight"], 0.85)

    def test_normalization_and_correction(self):
        rng = np.random.default_rng(150)
        base = rng.normal(size=(2, 8, 15))
        shift = rng.uniform(-0.5, 0.5, base.shape)
        labels, logr = pr.propose(base, shift, 24000, 31)
        self.assertLessEqual(logr.max(), np.log(4))
        np.testing.assert_allclose(np.exp(logr).mean(1), 1.0, atol=0.015)
        p, _ = pr.summaries(labels, logr)
        a = torch.tensor(base, requires_grad=True)
        v = torch.autograd.grad(pr.partition(a).sum(), a)[0].numpy()
        ref = np.concatenate(
            [v[:, :, :8], v[:, :, 9:].sum(2, keepdims=True), v[:, :, 8:9]], 2
        )
        np.testing.assert_allclose(p, ref, atol=0.017)
        np.testing.assert_allclose(
            pr.log_ratio(base, np.zeros_like(base), labels), 0.0, atol=1.0e-12
        )
        np.testing.assert_allclose(
            pr.log_ratio(base, shift + 7.0, labels), logr, atol=1.0e-11
        )
        self.assertLessEqual(p[:, :, :8].sum(1).max(), 1 + 1.0e-12)
        torch.testing.assert_close(
            pr.log_second(
                torch.zeros_like(a), a, torch.tensor(labels).long(), torch.tensor(logr)
            ),
            torch.zeros(2, dtype=torch.float64),
        )

    def test_mask_is_not_read(self):
        rng = np.random.default_rng(101)
        clips = rng.normal(size=(5, 10, 25, 25)) + 1j * rng.normal(size=(5, 10, 25, 25))
        a = pr.native_obs(clips)
        clips[:, 4] = np.nan
        for x, y in zip(a, pr.native_obs(clips)):
            np.testing.assert_equal(x, y)
            self.assertTrue(np.isfinite(y).all())

    def test_native_image(self):
        rng = np.random.default_rng(100)
        x, v, r = rng.normal(size=(3, 1, 8, 2))
        t = np.array([[3, 2, 6, 3, 4, 5, 2, 4]])
        theta = np.array([0.8, 0.03, 0.004, 0.1, -0.1, 0.9])
        trust = rng.uniform(0.3, 0.8, size=(1, 8, 1))
        anchor = np.exp(1j * rng.normal(size=(1, 8)))
        field = rng.normal(size=(1, 6, 25, 25)) + 1j * rng.normal(size=(1, 6, 25, 25))
        a = np.r_[0.0, np.ones(5)]
        P = np.diag(a) - np.outer(a, a) / 5
        data = np.einsum("ht,btij->bhij", P, field)
        gram = np.zeros((6, 6, 25, 25), complex)
        gram[:, :, 0, 0] = P
        args = x, v, r, t, theta, trust, anchor, data, gram, np.zeros((1, 8, 15))
        labels = np.array([[0, 4, 1, 9, 10, 14, 8, 8]])
        e = rng.normal(size=(1, 8, 6, 2))
        with tempfile.TemporaryDirectory() as f:
            fn = pr.compile_native(f)
            ll, out = pr.conditional_images(fn, args, 0, labels, e)
            kernel = pr.mb.compile_sampler(f)
            result = pr.mb.run(kernel, args, 0, 1, 1, inspect=(labels, e))
            self.assertAlmostEqual(ll[0], result[-1][0])
            gains = result[-2][0]
        pos = pr.hb.paths((x, v, t, r), labels, e)
        h = np.zeros((25, 25), complex)
        h[0, 0] = 1
        ref = np.zeros_like(h)
        s = 0
        for i, j in enumerate(labels[0]):
            d = t[0, j] if j < 8 else j - 8
            for k in range(d):
                ref += (
                    gains[s]
                    * pr.cf.atom(h, pos[0, i, k])
                    * (5 if j < 8 and k == d - 1 else 1.3)
                    * (1 if k == 0 else -0.2)
                )
                s += 1
        for j in range(8):
            if j not in labels[0]:
                ref -= gains[s] * pr.cf.atom(h, r[0, j])
                s += 1
        np.testing.assert_allclose(out[0], ref, atol=1.0e-10)
