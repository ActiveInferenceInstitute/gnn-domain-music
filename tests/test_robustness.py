import json
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.robustness import study


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.pilot = json.loads((root / "evidence/pilot.json").read_text())

    def test_matched_cue_contrast(self):
        result = study(self.pilot)
        by_size = result["outputs"]["by_size"]
        duet, quartet = by_size[2], by_size[4]
        self.assertEqual(result["panel"]["values"], [-0.364, -0.047, 0.088, -0.156])
        for row in (duet, quartet):
            self.assertEqual(row["role_probability_gains"], 10)
        self.assertEqual([duet["timing_error_improvements"], quartet["timing_error_improvements"]],
                         [7, 1])

        differences = sorted(episode["scores"]["switching"]["median_absolute_error_ms"] -
                             episode["masked_scores"]["switching"]["median_absolute_error_ms"]
                             for episode in self.pilot["episodes"] if episode["voices"] == 4)
        self.assertEqual(quartet["omit_one_seed_range_ms"], differences[4:6])

    def test_missing_duplicate_and_changed_control(self):
        missing = deepcopy(self.pilot)
        missing["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "complete set"):
            study(missing)

        duplicate = deepcopy(self.pilot)
        duplicate["episodes"].append(duplicate["episodes"][0])
        with self.assertRaisesRegex(ValueError, "duplicate performance"):
            study(duplicate)

        self.pilot["episodes"][0]["masked_scores"]["symmetric"]["median_absolute_error_ms"] += 1
        with self.assertRaisesRegex(ValueError, "symmetric control"):
            study(self.pilot)
