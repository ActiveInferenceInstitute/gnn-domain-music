"""Test independent risk identities and negative controls with finite kernels."""

import json
import math
import unittest
from fractions import Fraction as Q

from scripts.report_market import ROOT, comparison, measure


class PricedReports(unittest.TestCase):
    binary = [[0.9, 0.1], [0.1, 0.9]]

    def test_randomization_removes_all_binary_information(self):
        r = comparison(0.5, self.binary, 0.5)
        self.assertFalse(r["recoverable"])
        self.assertEqual(r["extra_error"], "2/5")
        self.assertAlmostEqual(
            r["discount_nats"], math.log(2) + 0.1 * math.log(0.1) + 0.9 * math.log(0.9)
        )
        witness = r["separation"]
        self.assertGreater(Q(witness["target"]), Q(witness["upper_bound"]))

    def test_free_report_can_still_lose_to_skipping(self):
        r = comparison(0.5, self.binary, 0.5)
        self.assertEqual(r["calibrated_max_fee_nats"], 0)
        self.assertLess(r["stale_max_fee_nats"], 0)
        self.assertAlmostEqual(
            r["stale_max_fee_nats"], r["information_nats"] - r["stale_discount_nats"]
        )

    def test_nearly_swapped_exact_labels_are_not_a_permutation(self):
        eps = Q(10**14 - 1, 10**14)
        result = comparison(Q(1, 2), self.binary, eps)
        self.assertEqual(result["swap"], str(eps))
        self.assertFalse(result["recoverable"])
        self.assertEqual(Q(result["extra_error"]), Q(4, 5 * 10**14))
        # For float inputs, never silently discard the complementary event.
        with self.assertRaisesRegex(ValueError, "support"):
            comparison(0.5, self.binary, float(eps))

    def test_permutation_reversible_but_old_decoder_suboptimal(self):
        r = comparison(0.5, self.binary, 1)
        self.assertTrue(r["recoverable"])
        self.assertEqual(r["discount_nats"], 0)
        self.assertAlmostEqual(r["decoder_penalty_nats"], 0.8 * math.log(9))

    def test_uninformative_channel_has_no_discount(self):
        r = comparison(0.2, [[0.6, 0.4]] * 2)
        self.assertTrue(r["recoverable"])
        self.assertEqual(r["stale_discount_nats"], 0)

    def test_common_decision_hides_information_loss(self):
        r = comparison(0.05, self.binary)
        self.assertFalse(r["recoverable"])
        self.assertEqual(r["extra_error"], "0")
        self.assertGreater(r["discount_nats"], 0)

    def test_third_outcome_survives_randomization(self):
        r = comparison(0.5, [[0.7, 0.1, 0.2], [0.1, 0.3, 0.6]], 0.5)
        self.assertEqual(r["coarse_error"], "3/10")
        self.assertEqual(r["postprocessor"][2], [0, 0, 2])

    def test_reject_unknown_support_and_invalid_kernels(self):
        for bad in (
            [[1, 0], [0, 1]],
            [[1, 0.1], [0.1, 0.9]],
            [[0.1, 0.9], [0.9]],
            [[True, 0], [0, 1]],
        ):
            with self.subTest(raw=bad), self.assertRaises(ValueError):
                comparison(0.5, bad)
        with self.assertRaises(ValueError):
            comparison(0, self.binary)

    def test_locked_scenarios_recomputed(self):
        saved = json.loads((ROOT / "evidence/report-market.json").read_bytes())
        self.assertEqual(saved, json.loads(json.dumps(measure())))
        rows = saved["scenarios"]
        cases = [rows["skip_early"]] if "skip_early" in rows else list(rows.values())
        for test in cases:
            self.assertFalse(test["recoverable"])
            self.assertGreater(test["discount_nats"], 0)
            self.assertGreater(test["stale_discount_nats"], test["discount_nats"])
