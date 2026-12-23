"""Offline tests for the synthetic recovery experiment."""

import random
import unittest

from evaluate import aggregate, assess, distort, forward, sample_pair, score, trials

MODEL = {
    "labels": ["A", "B"],
    "prior": [0.7, 0.3],
    "transition": [[0.8, 0.3], [0.2, 0.7]],
    "emission": [[0.9, 0.2], [0.1, 0.8]],
}


class EvaluationTests(unittest.TestCase):
    def test_worlds_are_paired_and_repeatable(self):
        spec = {"parameters": MODEL, "bars": 16}
        cases = trials(spec, 4, 3, "fixture")
        self.assertEqual(cases, trials(spec, 4, 3, "fixture"))
        for start in range(0, 12, 4):
            group = cases[start:start + 4]
            self.assertTrue(all(row["truth"] == group[0]["truth"] for row in group))
            self.assertTrue(all(row["model"]["cues"] is not None for row in group))
            dropout, mixed = group[1]["model"]["cues"], group[3]["model"]["cues"]
            self.assertEqual([i for i, v in enumerate(dropout) if v is None],
                             [i for i, v in enumerate(mixed) if v is None])
            burst = [i for i, v in enumerate(group[2]["model"]["cues"]) if v is None]
            self.assertEqual(burst, list(range(burst[0], burst[0] + 6)))

    def test_substitutions_never_match_original_cue(self):
        scenario = {"missing": 0, "burst_fraction": 0, "substitution": 1}
        self.assertEqual(distort([1, 2, 1], 2, scenario, random.Random(1)), ([2, 1, 2], [0, 1, 2]))

    def test_proper_scores_and_prior_prediction(self):
        paths = forward(MODEL, [None, None])
        self.assertAlmostEqual(paths[1][0], 0.65)
        observed = forward(MODEL, [2])[0]
        self.assertAlmostEqual(observed[0], 0.07 / 0.31)
        loss = score([1, 2], [[0.8, 0.2], [0.1, 0.9]], [0, 1])
        self.assertEqual(loss["accuracy"], 2)
        self.assertAlmostEqual(loss["brier"], 0.1)

    def test_pair_sampler_uses_one_cartesian_path(self):
        parameters = MODEL | {"emission": [[1, 0], [0, 1]]}
        joint = {"prior": [0, 1], "transition": [[1, 1], [0, 0]]}
        pairs = [(0, 1), (1, 0)]
        harmony, melody = sample_pair(joint, pairs, [parameters, parameters], 3, random.Random(5))
        self.assertEqual(harmony, ([2, 1, 1], [2, 1, 1]))
        self.assertEqual(melody, ([1, 2, 2], [1, 2, 2]))

    def test_all_missing_smoother_and_filter_agree(self):
        model = MODEL | {"cues": [None, None]}
        case = {"model": model, "truth": [1, 2], "substituted": []}
        result, error = assess(case, {"posterior": forward(model, model["cues"])})
        self.assertLess(error, 1e-14)
        self.assertIsNone(aggregate([result["observed"]], random.Random(5))["estimates"])
        missing = aggregate([result["missing"]], random.Random(5))
        self.assertEqual(missing["bars"], 2)
        self.assertEqual(missing["paired_smoother_minus_filter"]["log_loss"]["mean"], 0)


if __name__ == "__main__":
    unittest.main()
