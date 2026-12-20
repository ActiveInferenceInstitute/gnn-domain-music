"""Checks on masking and musical error denominators."""

from dataclasses import replace
import unittest

from real_midi.score import Note, Score, Track
from real_midi.study import map_scores, metrics, note_scores, onset_timing, pooled, target_recovery


class StudyScoringTests(unittest.TestCase):
    def test_note_scores_only_masked_polyphonic_cells(self):
        payload = {
            "truth": {"right:60": [1, 1, 0], "left:48": [2, 2, 0]},
            "observed": {"right:60": [0, None, None], "left:48": [0, None, None]},
            "recovered": {"right:60": [0, 1, 1], "left:48": [0, 2, 0]},
        }
        before = note_scores(payload, "observed")
        after = note_scores(payload, "recovered")
        self.assertEqual(before["masked_cells"], 4)
        self.assertEqual(before["attack"]["false_negative"], 1)
        self.assertIsNone(before["attack"]["precision"])
        self.assertEqual(after["active"]["false_positive"], 1)
        self.assertEqual(after["active"]["true_positive"], 2)
        self.assertAlmostEqual(after["attack"]["f1"], 2 / 3)
        self.assertAlmostEqual(after["active"]["f1"], 4 / 5)

    def test_note_baseline_cannot_hide_materialized_attacks(self):
        payload = {"truth": {"lane": [1, 0]}, "observed": {"lane": [None, None]},
                   "baseline": {"lane": [0, 1]}}
        result = note_scores(payload, "observed")["attack"]
        self.assertEqual((result["false_positive"], result["false_negative"]), (1, 1))

    def test_unique_masked_attacks_report_raw_onset_tick_error(self):
        source = Score(480, 240, (Note(0, 0, 60, 119, 239, 80),), (), (), (Track(0, "", {}),))
        after = replace(source, notes=(Note(0, 0, 60, 120, 240, 80),))
        detail = {"step_per_quarter": 4, "observed": {"0:0:60": [0, None]}}
        result = onset_timing(source, after, detail)
        self.assertEqual(result["reference_attacks"], 1)
        self.assertEqual(result["unique_matched_attacks"], 1)
        self.assertEqual(result["mae_ticks"], 1)

    def test_masked_tempo_and_meter_have_distinct_metrics(self):
        tempo = {"truth": [500_000, 1_000_000], "observed": [600_000, 500_000],
                 "visible": [True, False]}
        meter = {"truth": [(4, 4), (3, 4)], "recovered": [[3, 4], [3, 4]],
                 "visible": [True, False]}
        self.assertEqual(map_scores(tempo, "tempo", "observed")["mae_bpm"], 60)
        self.assertEqual(map_scores(meter, "meter", "recovered")["accuracy"], 1)
        tempo["visible"] = [True, True]
        self.assertIsNone(map_scores(tempo, "tempo", "observed")["mae_bpm"])

    def test_change_requires_compatible_before_and_after(self):
        truth = [500000, 500000, 600000, 600000, 600000]
        detail = {
            "ticks": [0, 120, 240, 360, 480], "truth": truth, "visible": [True, True, False, False, True],
            "observed": [600000] * 5, "recovered": [500000, 500000, 500000, 600000, 600000],
        }
        observed = target_recovery(detail, "tempo", "observed", [240], 480)
        recovered = target_recovery(detail, "tempo", "recovered", [240], 480)
        self.assertIsNone(observed[0]["matched_tick"])
        self.assertEqual(recovered[0]["error_ticks"], 120)
        self.assertTrue(recovered[0]["masked_at_change"])

    def test_pooling_keeps_zero_counts_and_missing_denominators(self):
        empty = {"truth": {}, "observed": {}, "recovered": {}}
        tempo = {"ticks": [0, 120], "truth": [500000, 600000], "visible": [True, False],
                 "observed": [500000, 500000], "recovered": [500000, 600000]}
        meter = {"ticks": [0, 120], "truth": [[4, 4], [4, 4]], "visible": [True, True],
                 "observed": [[4, 4], [4, 4]], "recovered": [[4, 4], [4, 4]]}
        trial = {"metrics": metrics({"note": empty, "tempo": tempo, "meter": meter},
                                    {"tempo": [120], "meter": []}, 480)}
        summary = pooled([trial], "recovered")
        self.assertEqual(summary["tempo"]["masked_change_targets_matched"], 1)
        self.assertEqual(summary["tempo"]["mae_bpm"], 0)
        self.assertIsNone(summary["meter"]["accuracy"])
        self.assertIsNone(summary["notes"]["attack"]["f1"])


if __name__ == "__main__":
    unittest.main()
