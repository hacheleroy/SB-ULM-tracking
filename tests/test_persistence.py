import unittest
import json
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sbulm.persistence import (
    OUT,
    METHODS,
    build,
    blocks,
    endpoint,
    synthetic,
    continuation_scores,
    summarize,
    reliability,
    tensor_graph,
    risk,
    adjust,
)


class PersistenceTests(unittest.TestCase):
    def test_gap_and_adjacent_paths(self):
        p = {
            (0, 1): csr_matrix([[0.5]]),
            (1, 2): csr_matrix([[0.6]]),
            (0, 2): csr_matrix([[0.15]]),
        }
        np.testing.assert_allclose(endpoint(p, 0, 2), [[0.45]])
        np.testing.assert_allclose(endpoint(p, 0, 1), [[0.5]])

    def test_gradient_and_sparse_readout(self):
        frames, ids = synthetic(901, 0.2, 0.3)
        graph = build(frames, 0.2, np.array([1.0, -0.1, -1.0, -0.1, -0.3, -0.4, 0.15]))
        rec = tensor_graph(graph, ids)
        theta = torch.tensor(
            [0.1, 0.2, -0.3, 0.1, 0.4, 0.1, 0.2],
            dtype=torch.float64,
            requires_grad=True,
        )
        val = risk(theta, rec, 50)
        val.backward()
        delta = torch.arange(1.0, 8.0, dtype=torch.float64) / 7
        a = theta.detach()
        numeric = (
            risk(a + delta * 1e-5, rec, 50) - risk(a - delta * 1e-5, rec, 50)
        ) / 2e-5
        self.assertAlmostEqual(float(numeric), float(theta.grad @ delta), places=6)
        P = blocks(graph, a.numpy())
        scores = []
        for d in (1, 4, 8):
            group = []
            for t in range(10 - d):
                summary = summarize(
                    continuation_scores(endpoint(P, t, d), ids[t], ids[t + d])
                )
                group.append(summary["brier"])
                self.assertEqual(summary["overshoot"], 0)
            scores.append(np.mean(group))
        self.assertAlmostEqual(np.mean(scores), val.item(), places=9)

    def test_null_is_not_an_identity(self):
        u = np.array([1, 2, -1])
        v = np.array([1, 3, -1])
        m = summarize(continuation_scores(np.diag([1.0, 0.6, 0.5]), u, v))
        self.assertEqual(m["positive"], 1)
        self.assertEqual(m["no_match"], 1)
        self.assertAlmostEqual(m["false_continuation"], 0.6)
        self.assertAlmostEqual(m["brier"], 2 * (0.6**2 + 0.5**2) / 3)
        self.assertAlmostEqual(m["loss"], 0.6**2)

    def test_tied_roc(self):
        f = reliability([np.array([[0.25, i % 2, 1] for i in range(30)])])
        self.assertEqual(f["auc"], 0.5)
        self.assertEqual(f["fpr50"], 0.5)

    def test_saved_protocol(self):
        results = json.loads((OUT / "persistence.json").read_text())
        for k in (1, 2):
            a = results[f"simu{k}"]
            self.assertEqual(len(a["stress"]), 64)
            self.assertEqual(len(a["tiles"]["rows"]), 20)
            self.assertEqual(len(a["fit"]["params"]["Adaptive"]), 7)
            table = a["field"]
            for n in METHODS:
                self.assertEqual(len(table[n]["windows"]), 10)
                r = table[n]["8"]
                self.assertEqual(r["positive"], [3285, 26719][k - 1])
                self.assertEqual(r["overshoot"], 0)
                diag = table[n]["diagnostics"]
                self.assertEqual(diag["missed"][0] + diag["absent"][0], r["no_match"])
                self.assertAlmostEqual(
                    sum(
                        w["8"]["brier"] * w["8"]["sources"] for w in table[n]["windows"]
                    )
                    / r["sources"],
                    r["brier"],
                )
