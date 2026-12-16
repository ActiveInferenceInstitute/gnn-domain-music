"""Analytic and negative controls on shared paired inference."""

from copy import deepcopy
import json
import math
from pathlib import Path
import unittest
from .paired_inference import analyze, paired_moments, predictive, study, extract, PHASES


class PairedInferenceTests(unittest.TestCase):
    def test_tie_preserves_conditional(self):
        result = predictive(0, 0, 128)
        self.assertEqual(result["conditional"], [0.5, 0.5])
        self.assertFalse(result["conditional_identified"])
        self.assertAlmostEqual(result["predictive"][1], 128.5 / 129)
        self.assertEqual(result["predictive"][0], result["predictive"][2])

    def test_swapping_arms_reverses_prediction(self):
        for prior in (0.5, 1, 2):
            a = predictive(5, 1, 7, prior)
            b = predictive(1, 5, 7, prior)
            self.assertAlmostEqual(a["predictive"][0], b["predictive"][2])
            self.assertAlmostEqual(sum(a["predictive"]), 1)
            self.assertNotEqual(a["conditional"], b["conditional"])

    def test_closed_form_uniform_simplex(self):
        # For two labels the first weight is uniform on the unit interval.
        r = paired_moments([[0, 1], [2, -3]])
        self.assertEqual(r["mean"], [1, -1])
        self.assertAlmostEqual(r["covariance"][0][0], 1 / 3)
        self.assertAlmostEqual(r["covariance"][0][1], -2 / 3)

    def test_phase_dependence(self):
        values = {k: [[1, 1], [-1, -1]] for k in PHASES}
        self.assertEqual(analyze(values)["shift"]["sd"], [0.0, 0.0])
        crossed = deepcopy(values)
        crossed["stress"].reverse()
        self.assertAlmostEqual(analyze(crossed)["shift"]["sd"][0], 2 / math.sqrt(3))
        self.assertEqual(analyze(values)["phases"], analyze(crossed)["phases"])

    def test_bad_model_refused(self):
        for x in (-1, 1.0, True):
            self.assertRaises(ValueError, predictive, x, 0, 1)
        for x in (0, -1, float("inf"), float("nan"), True):
            self.assertRaises(ValueError, predictive, 2, 0, 1, x)
        for x in ([], [[1]], [[1], [False]], [[2], [math.nan]], [[0, 2], [1]]):
            self.assertRaises(ValueError, paired_moments, x)

    def test_standalone_results(self):
        root = Path(__file__).resolve().parents[2]
        packet = json.loads((root / "evidence/inference.json").read_bytes())
        if (root / "domain.json").is_file():
            for key in ("primary", "second"):
                self.assertEqual(study(root, key), packet[key])
                receipt = json.loads((root / "evidence" / (key + ".json")).read_bytes())
                spec = json.loads((root / "studies" / key / "design.json").read_bytes())
                receipt["phases"]["stress"]["rows"][0]["seed"] += 1
                self.assertRaises(ValueError, extract, receipt, spec)
        else:
            self.assertEqual(len(packet), 20)
            self.assertEqual(sum(x["shift"]["n"] for x in packet.values()), 2560)

    def test_large_prior_and_malformed_backend(self):
        from .paired_inference import check_fit

        self.assertEqual(predictive(0, 0, 0, 1e308)["predictive"], [0.25, 0.5, 0.25])
        for bad in (
            {"wrong": True},
            {"score": [float("nan")]},
            {"score": [3.0]},
            {"score": []},
            {"score": [True]},
        ):
            self.assertRaises(ValueError, check_fit, {"score": [1.0]}, bad)
