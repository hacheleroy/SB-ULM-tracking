import unittest

import numpy as np
from scipy.special import log_expit, softmax

from sbulm.inference import enumerate_association_posterior
from sbulm.learned_proposal import exact_lookahead, fit, run, scenes
from sbulm.simulation import CrossingConfig, simulate_crossing


class ProposalTests(unittest.TestCase):
    def test_exact_teacher_and_last_two_decisions(self):
        for sigma in (.075, .15):
            seq = simulate_crossing(CrossingConfig(localization_std=sigma), seed=773)[1]
            ref = enumerate_association_posterior(
                seq, localization_std=sigma, initial_velocity_std=.6
            )
            signs, logp, x = run(scenes(773, 1, sigma), sigma)
            np.testing.assert_array_equal(signs[0], 1-2*ref.associations[:, 1:, 0])
            np.testing.assert_allclose(softmax(logp[0]), ref.probabilities, atol=1e-12)
            q = np.exp(log_expit(x[0, :, -2:, :2].sum(axis=-1)).sum(axis=-1))
            conditional = softmax(logp.reshape(-1, 4), axis=1)
            np.testing.assert_allclose(q.reshape(-1, 4), conditional, atol=1e-12)

    def test_permutation_and_axis_swap(self):
        d = scenes(455, 2, .15)
        changed = d.copy()
        changed[:, 4] *= -1
        _, _, x = run(d, .15)
        _, _, other = run(changed[..., ::-1], .15)
        np.testing.assert_allclose(x, other[:, np.arange(256) ^ 16], atol=1e-12)

    def test_sampling_matches_normalized_distribution(self):
        d = scenes(320, 1, .15)
        _, _, x = run(d, .15)
        w = np.array([.9, .7, .5, .1])
        q = np.exp(log_expit(x[0]@w).sum(axis=1))
        self.assertAlmostEqual(q.sum(), 1.)
        paths, _, features = run(d, .15, weights=w, draws=8000, rng=np.random.default_rng(7))
        index = (paths[0] < 0) @ 2**np.arange(7, -1, -1)
        np.testing.assert_allclose(features[0], x[0, index], atol=1e-12)
        np.testing.assert_allclose(np.bincount(index, minlength=256)/len(index), q, atol=.02)

    def test_fit_reduces_cross_entropy(self):
        _, lp, x = run(scenes(556, 32, .15), .15)
        p = softmax(lp, axis=1)
        w = fit(x, p)
        self.assertGreater((p*log_expit(x@w).sum(-1)).sum(),
                           (p*log_expit(x[..., 0]).sum(-1)).sum())

    def test_exact_lookahead_limits(self):
        _, scores, x = run(scenes(601, 3, .15), .15, prefixes=True)
        for h in (0, 1):
            q = np.exp(log_expit(x[..., :h+1].sum(axis=-1)).sum(axis=-1))
            np.testing.assert_allclose(q, exact_lookahead(scores, h), atol=1e-12)
        np.testing.assert_allclose(softmax(scores[..., -1], axis=1),
                                   exact_lookahead(scores, 7), atol=1e-12)
