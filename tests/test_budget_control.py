import unittest, json
import numpy as np
import torch
from sbulm.budget_control import Joint, bp, OUT, BUDGET, REPEATS


class TestBudget(unittest.TestCase):
    def test_chain_and_competition(self):
        z = np.full((3, 4), -np.inf)
        z[:, 3] = 0
        z[0, 1] = z[1, 2] = 0
        np.testing.assert_allclose(bp(z)[0], [1, 0.5, 0.25])
        z[0, 1] = -np.inf
        z[0, 2] = 0
        np.testing.assert_allclose(bp(z)[:2, 2], [1 / 3, 1 / 3])

    def test_both_heads_train_shared_weights(self):
        m = Joint()
        for v in [m(torch.ones(2, 7)), m.cv(torch.ones(2, 8))]:
            m.zero_grad()
            v.sum().backward()
            self.assertGreater(m.trunk[1].weight.grad.abs().sum().item(), 0)

    def test_deadlines(self):
        data = json.loads((OUT / "budget_control.json").read_text())
        self.assertEqual(len(data["rows"]), 16)
        for r in data["rows"]:
            for tag in ["Raw", "Control", "BP"]:
                self.assertEqual(len(r["timing"][tag]), REPEATS)
                for k, ms in r["timing"][tag]:
                    self.assertTrue(k >= 0 and 0 < ms <= BUDGET)
            for tag in ["Raw", "Control", "BP", "Paired"]:
                a = r[tag]
                self.assertAlmostEqual(
                    a["mse"], a["bias2"] + a["floor"] + a["variance"]
                )
