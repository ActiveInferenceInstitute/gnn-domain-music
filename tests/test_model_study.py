import json
import unittest
from dataclasses import replace

from scripts.model_study import FIXTURE, ROOT, brier, load_config, reweight


class RoleDecisionTests(unittest.TestCase):
    def test_brier_identity_and_bounds(self):
        self.assertEqual(brier([0, 0, 1], 2), 0)
        self.assertEqual(brier([1, 0, 0], 2), 2)
        self.assertEqual(brier([0.25] * 4, 1), 0.75)
        with self.assertRaises(ValueError):
            brier([0.75, 0.75], 0)

    def test_zero_gain_disconnects_timing_and_role(self):
        config = load_config(FIXTURE)
        for voices in config.voices:
            x = reweight(config, 3, voices)
            self.assertEqual(x["contrasts"][0]["timing_delta_ms"], 0)
            self.assertNotEqual(x["brier_delta"], 0)
            self.assertEqual(x["contrasts"][0]["gain"], 0)

    def test_null_cue_channel_has_no_effect(self):
        config = load_config(FIXTURE)
        control = replace(config, leader_cue_probability=config.follower_cue_probability)
        x = reweight(control, 2, 4)
        self.assertEqual(x["brier_delta"], 0)
        self.assertTrue(all(item["timing_delta_ms"] == 0 for item in x["contrasts"]))

    def test_default_gain_matches_pilot(self):
        output = json.loads((ROOT / "evidence/model-study.json").read_bytes())
        pilot = json.loads((ROOT / "evidence/pilot.json").read_bytes())
        index = {(r["seed"], r["voices"]): r for r in pilot["episodes"]}
        for row in output["performances"]:
            p = index[row["seed"], row["voices"]]
            std = next(x for x in row["contrasts"] if x["gain"] == 0.6)
            self.assertEqual(std["visible_ms"], p["scores"]["switching"]["median_absolute_error_ms"])
            self.assertEqual(std["masked_ms"], p["masked_scores"]["switching"]["median_absolute_error_ms"])
