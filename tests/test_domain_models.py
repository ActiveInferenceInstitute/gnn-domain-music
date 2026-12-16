import unittest

from studies.primary import operators as tempo
from studies.second import operators as harmony


class TempoTest(unittest.TestCase):
    def test_late_report_weight_and_next_beat_score(self):
        p = dict(tempo.SPEC["parameters"], nominal=400, decay=0.5, prior_weight=1, shock_beat=2)
        reports = [[], [{"emission": 0, "period": 500}, {"emission": 1, "period": 400}]]
        world = {"conditions": [{"beat_period": [500, 400, 400], "period_reports": reports}]}
        view = tempo.observe(world, p)
        self.assertEqual(view, {"conditions": [reports]})
        baseline = tempo.decide(view, p, "delivery_recency")
        proposal = tempo.decide(view, p, "emission_recency")
        self.assertEqual(baseline["period_forecast"][0][0], 400)
        self.assertAlmostEqual(baseline["period_forecast"][0][1], 433 + 1/3)
        self.assertAlmostEqual(proposal["period_forecast"][0][1], 420)
        self.assertEqual(tempo.score(world, proposal, p), {"score": 10, "recovery": 20})

    def test_immediate_or_fully_absent_cues(self):
        p = tempo.SPEC["parameters"]
        world = tempo.generate(456, p)
        view = {"conditions": [world["conditions"][0]["period_reports"], [[], []]]}
        self.assertEqual(tempo.decide(view, p, "delivery_recency"), tempo.decide(view, p, "emission_recency"))

    def test_factorial_shock_leaves_pre_shock_periods_unchanged(self):
        p = tempo.SPEC["parameters"]
        cases = tempo.generate(456, p)["conditions"]
        start = p["shock_beat"]
        self.assertEqual(cases[0]["beat_period"][:start], cases[1]["beat_period"][:start])
        self.assertAlmostEqual(abs(cases[0]["beat_period"][start] - cases[1]["beat_period"][start]), p["shock"])
        self.assertEqual(cases[0]["beat_period"], cases[6]["beat_period"])
        self.assertNotEqual(cases[0]["period_reports"], cases[2]["period_reports"])
        self.assertNotEqual(cases[0]["period_reports"], cases[4]["period_reports"])


class HarmonyTest(unittest.TestCase):
    def test_leaky_tonic_evidence(self):
        p = dict(harmony.SPEC["parameters"], modulation=2, retention=0)
        worlds = {"tonal_center": [0, 0, 7], "pitch_classes": [[0, 4, 7], [0, 4, 7], [2, 7, 11]]}
        obs = harmony.observe(worlds, p)
        self.assertEqual(set(obs), {"pitch_classes"})
        old = harmony.decide(obs, p, "cumulative_key")
        new = harmony.decide(obs, p, "adaptive_key")
        self.assertEqual(old["key_estimate"], [0, 0, 0])
        self.assertEqual(new["key_estimate"], [0, 0, 7])
        self.assertEqual(harmony.score(worlds, old, p), {"score": 1/3, "recovery": 1})
        self.assertEqual(harmony.score(worlds, new, p), {"score": 0, "recovery": 0})

    def test_empty_chord_retains_previous_key(self):
        p = harmony.SPEC["parameters"]
        view = {"pitch_classes": [[2, 7, 11], [], []]}
        self.assertEqual(harmony.decide(view, p, "adaptive_key"), {"key_estimate": [7, 7, 7]})


if __name__ == "__main__":
    unittest.main()
