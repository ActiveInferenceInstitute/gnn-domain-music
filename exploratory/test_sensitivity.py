"""Local synthetic controls for the paired estimator and retained-study checks."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "sensitivity.py"
SPEC = importlib.util.spec_from_file_location("_sensitivity_diagnostic", SOURCE)
engine = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = engine
SPEC.loader.exec_module(engine)


def sample(seed, value):
    return engine.Row(seed, "w", "obs", ("a", "b"), (0, value), value)


class SensitivityTests(unittest.TestCase):
    def test_coverage_and_anchors(self):
        names = {f"{i:02}.{k}" for i in range(1, 11) for k in ("primary", "second")}
        self.assertEqual(set(engine.DESIGNS), names)
        self.assertEqual(set(engine.ANCHORS), names)
        self.assertEqual(len(set(engine.ANCHORS.values())), len(names))

    def test_header_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            test = Path(folder) / "input"
            test.write_bytes(b"A")
            commitment = engine.sha256(engine.sha256(b"A").digest()).hexdigest()
            engine.check_anchor([test], commitment)
            test.write_bytes(b"B")
            with self.assertRaises(ValueError):
                engine.check_anchor([test], commitment)

    def test_grid_respects_counts_and_probability_endpoints(self):
        self.assertEqual(engine.levels(5, 2), [5, 4, 3, 2])
        self.assertEqual(engine.levels(1, 2), [1, 2])
        self.assertEqual(engine.levels(0.6, 0.2), [0.6, 0.5, 0.4, 0.3, 0.2])
        for a, b in ((1, 1), (1, 0.5), (float("inf"), 1.0), (True, False)):
            with self.assertRaises(ValueError):
                engine.levels(a, b)

    def test_paired_interaction_accounts_for_shared_labels(self):
        # Label-level changes differ by 2 and 6. SE is 2, even with large offsets.
        def pair(a, b):
            return [sample(1, a), sample(2, b)]

        grid = [[pair(0, 100), pair(1, 98)], [pair(3, 103), pair(6, 107)]]
        self.assertEqual(engine.interaction(grid), [4.0, 2.0])
        self.assertEqual(engine.interaction([grid[0], grid[0]]), [0.0, 0.0])
        self.assertEqual(engine.interaction(grid[::-1]), [-4.0, 2.0])

    def test_duplicate_reordered_and_missing_labels_rejected(self):
        x, y = sample(1, 0), sample(2, 0)
        for a, b in (([x, y], [y, x]), ([x, x], [x, x]), ([x, y], [x])):
            with self.assertRaises(ValueError):
                engine.paired(a, b)

    def test_changed_world_need_not_change_policy_or_gain(self):
        original = [sample(1, 1), sample(2, -1), sample(3, 0)]
        altered = [
            engine.Row(1, "w2", "obs", ("a", "b"), (5, 6), 1),
            engine.Row(2, "w", "obs2", ("a", "c"), (0, 1), 1),
            engine.Row(3, "w", "obs", ("a", "c"), (0, 0), 0),
        ]
        counts = engine.changes(altered, original)["changed"]
        self.assertEqual(
            counts,
            dict(
                world=1,
                observation=1,
                output=2,
                score=2,
                gain=1,
                output_without_score=1,
                score_without_output=1,
                score_without_gain=1,
                strict_rank_flip=1,
            ),
        )

    def test_numerical_guards(self):
        for values in ([1], [1, float("nan")], [1, float("inf")]):
            with self.assertRaises(ValueError):
                engine.estimate(values)

    def test_retained_study_contrasts(self):
        for f in HERE.glob("*.json"):
            data = json.loads(f.read_bytes())
            if f.stem not in ("primary", "second"):
                continue
            self.assertTrue(data["exploratory"])
            self.assertFalse(data["smoke"])
            self.assertEqual(data["n"], 512)
            self.assertEqual(len(data["cells"]), 2 * len(data["levels"]))
            for j, context in enumerate(data["contexts"]):
                curve = [r for r in data["cells"] if r["context"] == context]
                self.assertEqual([r["value"] for r in curve], data["levels"])
                self.assertEqual(curve[0]["within_context"]["delta"], [0.0, 0.0])
                for cell in curve:
                    self.assertEqual(cell["between_contexts"] is None, j == 0)
                    self.assertAlmostEqual(
                        cell["gain"][0] - curve[0]["gain"][0],
                        cell["within_context"]["delta"][0],
                    )
                    counts = cell["within_context"]["changed"]
                    self.assertEqual(
                        counts["score"], counts["gain"] + counts["score_without_gain"]
                    )
                    self.assertLessEqual(counts["strict_rank_flip"], counts["gain"])
            m = len(data["levels"])
            delta = [
                data["cells"][k]["within_context"]["delta"][0] for k in (m - 1, -1)
            ]
            self.assertAlmostEqual(delta[1] - delta[0], data["interaction"][0])

    def test_embedded_domain_smoke(self):
        repo = HERE.parent
        if (repo / "domain.json").is_file():
            for key in ("primary", "second"):
                result = subprocess.check_output(
                    [sys.executable, "-I", "-B", SOURCE, repo, key, "--smoke"]
                )
                data = json.loads(result)
                self.assertEqual(data["n"], 4)
                self.assertTrue(data["smoke"])
                self.assertEqual(
                    data["study"],
                    json.loads((HERE / (key + ".json")).read_bytes())["study"],
                )


if __name__ == "__main__":
    unittest.main()
