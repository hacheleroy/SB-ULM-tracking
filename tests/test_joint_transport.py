import json
import unittest
import numpy as np
from sbulm.joint_transport import OUT, STEPS, audit, context, masks


class JointTests(unittest.TestCase):
    def test_external_owners(self):
        s = np.full((1, 10), 10)
        s[0, [0, 2, 7, 8]] = [5, 6, 8, 9]
        a, b = masks(s, np.array([2]), np.array([[5, 6, 8, 9, 10]]))
        np.testing.assert_array_equal(a, [[False, True, True, True, True]])
        np.testing.assert_array_equal(b, [[False, True, True, False, True]])

    def test_single_block(self):
        z = np.full((8, 9), -np.inf)
        z[:, -1] = 0
        z[:6, 6:8] = 0.5
        (_, _, x), h = context(z, np.arange(8))
        np.testing.assert_allclose(x.numpy(), h.numpy())

    def test_bias(self):
        v = audit([[0.0], [1.0]], np.array([[0.0], [1.0]]), 1)
        self.assertAlmostEqual(v["bias2"], -0.5)
        self.assertAlmostEqual(v["floor"], 0.25)
        self.assertAlmostEqual(v["variance"], 0.5)

    def test_saved_errors(self):
        rows = json.loads((OUT / "joint_transport.json").read_text())["rows"]
        self.assertEqual(len(rows), 16)
        for r in rows:
            for tag in ["Joint", "Frozen"]:
                self.assertEqual([x["sweeps"] for x in r[tag]], STEPS)
                for x in r[tag]:
                    self.assertAlmostEqual(
                        x["bias2"] + x["floor"] + x["variance"], x["mse"]
                    )
