import copy
from pathlib import Path
import unittest
from .experiment import gain, summarize, shift, registration, PHASES, KEYS
from .native import smoother, exact, match, inputs, reference


class ProtocolTests(unittest.TestCase):
    def test_fractional_gap_survives(self):
        self.assertEqual(gain(10**12, 10**12 + 1, "max"), 1)
        self.assertEqual(gain(2**55 + 1, float(2**55), "min"), 1)

    def test_distinct_actions_can_tie(self):
        s = summarize(
            [dict(seed=i, changed=i == 1, gain=0, recovery=0.0) for i in range(2)]
        )
        self.assertEqual((s["changed_ties"], s["ties"]), (1, 2))
        self.assertFalse(s["priors"]["0.5"]["conditional_identified"])

    def test_seed_order(self):
        a = [dict(seed=i, gain=i) for i in (1, 2)]
        with self.assertRaises(ValueError):
            shift({"m": {"rows": a}, "s": {"rows": a[::-1]}}, "s", "m")

    def test_smoothing(self):
        c = dict(
            prior=[0.5, 0.5],
            likelihood=[[0.8, 0.2], [0.2, 0.8]],
            observations=[0, 1],
            transition=[[1.0, 0.0], [0.0, 1.0]],
        )
        match([0.8, 0.2], exact(c)[0])
        match([[0.5, 0.5], [0.5, 0.5]], smoother(c))
        wrong = copy.deepcopy(c)
        wrong["transition"] = [[0.0, 1.0], [1.0, 0.0]]
        with self.assertRaises(ValueError):
            match(smoother(c), smoother(wrong))

    def test_impossible_observation(self):
        c = dict(
            prior=[0.5, 0.5],
            likelihood=[[0, 0], [1, 1]],
            observations=[0],
            transition=[[1.0, 0.0], [0.0, 1.0]],
        )
        with self.assertRaises(ValueError):
            smoother(c)

    def test_reject_swapped_models(self):
        with self.assertRaises(ValueError):
            match({"generated_model": "x"}, {"generated_model": "y"})

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            match(0.0, float("nan"))

    def test_datasets(self):
        root = Path.cwd()
        for key in KEYS:
            protocol = registration(root, key)
            a = inputs(root, key, "historical")
            b = inputs(root, key, "validation")
            self.assertEqual(a[0], protocol["study"])
            self.assertEqual(b[0], a[0])
            self.assertNotEqual(a[1], b[1])
            self.assertEqual((len(a[2]["stress"]), len(b[2]["stress"])), (128, 512))
            self.assertNotEqual(
                protocol["intervention"]["stress"], protocol["intervention"]["restored"]
            )
