import unittest

import numpy as np
from scipy.special import softmax

from sbulm.inference import enumerate_association_posterior
from sbulm.simulation import MultiSlotCrossingConfig, simulate_multislot_crossing
from sbulm.three_bubbles import fit, proposal, run, scenes


class ThreeTests(unittest.TestCase):
    def test_reference_and_lookahead(self):
        config = MultiSlotCrossingConfig(n_frames=4, central_separation=.12, localization_std=.12)
        seq = simulate_multislot_crossing(config, seed=43)[1]
        ref = enumerate_association_posterior(seq, localization_std=.12, initial_velocity_std=.6)
        lp, x = run(np.asarray(seq.detections)[None], .12)
        np.testing.assert_allclose(np.exp(lp[0]), ref.probabilities, atol=1e-12)
        q = proposal(x, [1., 1.])
        np.testing.assert_allclose(softmax(q.reshape(-1, 36), axis=1),
                                   softmax(lp.reshape(-1, 36), axis=1), atol=1e-11)

    def test_sampling_and_fit(self):
        data = scenes(810, 24, .24)
        lp, x = run(data, .24)
        w = fit(lp, x)
        lq = proposal(x, w)
        np.testing.assert_allclose(np.exp(lq).sum(axis=1), 1., atol=1e-12)
        self.assertGreater((np.exp(lp)*(lq-proposal(x, [1.]))).sum(), 0)
        idx = run(data[:1], .24, w, draws=5000, seed=881)[0]
        np.testing.assert_allclose(np.bincount(idx, minlength=1296)/len(idx),
                                   np.exp(lq[0]), atol=.022)

    def test_importance_weights(self):
        data = scenes(935, 3, .24)
        lp, x = run(data, .24)
        w = [1., .7, .4]
        lq = proposal(x, w)
        idx, weight = run(data, .24, w, 48, 13, weighted=True)
        truth = softmax((lp-lq)[np.arange(len(data))[:, None], idx], axis=1)
        np.testing.assert_allclose(weight, truth, atol=1e-12)
