"""Edge conditions and independent oracle for the optional sensing model."""
from pathlib import Path
import json
import unittest
from scripts.acquisition import price, enumerate_risks, recompute, entropy, channels, outcomes
from reference import compute, read_model

ROOT = Path(__file__).resolve().parents[2]


class AcquisitionTests(unittest.TestCase):
    def test_complete_policy_set(self):
        data = recompute()
        self.assertEqual(data, (ROOT / "evidence/acquisition.json").read_bytes())
        result = json.loads(data)
        for row in result["sweep"]:
            plans = row["plans"]
            self.assertEqual(len(plans), 2 + 2 ** len(result["first_channel"][0]))
            self.assertEqual(len({(p["early"], tuple(p["late"])) for p in plans}), len(plans))
            self.assertAlmostEqual(row["best"]["risk"], min(p["risk"] for p in plans))
            self.assertLessEqual(row["best"]["risk"], row["fixed_risk"] + 1e-12)
            self.assertGreaterEqual(row["saving"], 0)

    def test_uninformative_and_perfect_sensors(self):
        flat = ((.1, .9), (.1, .9))
        truth = ((1, 0), (0, 1))
        prior = .35
        none, _ = price(prior, flat, flat, (1, 0), (0.05, 0.05))
        self.assertAlmostEqual(none["risk"], entropy(prior))
        self.assertFalse(none["buy_first"])
        early, _ = price(prior, truth, truth, (1, 0), (.02, .11))
        self.assertTrue(early["buy_first"])
        self.assertAlmostEqual(early["risk"], .02)
        # A complete reset erases the value of a perfect early observation.
        reset, _ = price(prior, truth, truth, (.5, .5), (.02, .11))
        self.assertFalse(reset["buy_first"])
        self.assertAlmostEqual(reset["risk"], .11)
        self.assertTrue(reset["branches"][0]["buy_last"])

    def test_unreachable_paths_and_invalid_channels(self):
        exact = ((1, 0), (0, 1))
        self.assertEqual(list(outcomes(0, exact)), [(1, 1, 0)])
        self.assertEqual(min(x["risk"] for x in enumerate_risks(
            0, exact, exact, (1, 0), (0, 0))), 0)
        for bad in (((1, 1), (0, 1)), ((1, 0), (.5,)), ((1, 0), (-1, 2))):
            with self.assertRaises(ValueError):
                price(.5, bad, exact, (1, 0), (0, 0))
        with self.assertRaises(ValueError):
            price(.5, exact, exact, (1, 0), (0, float("nan")))

    def test_reduce_to_generic_reference(self):
        p = read_model()["parameters"]
        first, last, transition = channels(p)
        q = p["prior_yes"]
        expected = compute(p)
        if "copy_probability" in p:
            for action, sensor in (("repeat", first), ("fresh", last)):
                net = entropy(q) - sum(w * entropy(b) for _, w, b in outcomes(q, sensor))
                self.assertAlmostEqual(net - p[action+"_cost"], expected[action+"_net"])
        else:
            _, mass, b = list(outcomes(q, first))[0]
            pred = b * transition[0] + (1-b) * transition[1]
            _, final_mass, final = list(outcomes(pred, last))[1]
            self.assertAlmostEqual(mass * final_mass, expected["sequence_probability"])
            self.assertAlmostEqual(final, expected["last_posterior"])
