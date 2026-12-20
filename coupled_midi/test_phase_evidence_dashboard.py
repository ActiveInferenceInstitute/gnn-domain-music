import json
from pathlib import Path
import tempfile
import unittest

from coupled_midi.phase_evidence_dashboard import _curves, add_evidence_panel


class PhaseEvidenceDashboardTests(unittest.TestCase):
    def test_interior_mark_reads_its_own_change_state(self):
        matrix = {"score_excursion_quarters": 1, "rate_labels": ["base", "first", "second", "exit"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.15, .15, .15, .15], [.03, .09, .12, .16]]]}
        self.assertEqual(_curves(matrix, [2, 4, 6]), {"onset": [.09], "interior-1": [.12], "exit": [.16]})

    def test_embeds_paired_benchmark_and_native_stage_curves(self):
        before = {"reference_tick": 24, "masked_at_change": True,
                  "matched_tick": 12, "error_ticks": -12}
        after = before | {"matched_tick": 24, "error_ticks": 0}
        trial = {"work": "test-work", "seed": 4,
                 "metrics": {"timing": {"tempo": {"target_changes": [before]}},
                             "phase": {"tempo": {"target_changes": [after]}}}}
        matrix = {"ticks": [0, 12, 24, 36, 48], "score_excursion_quarters": .5,
                  "score_rate_gap": [0, 48], "rate_labels": ["initial", "excursion", "returned"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.5, .1, .1], [.0, .2, .1]]] * 5}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            page = folder / "index.html"
            page.write_text('<html><head></head><body><main></main><script id="matrix-data"></script></body></html>')
            for name, value in [("timing.json", matrix), ("phase.json", matrix | {"score_excursion_phase": .5}),
                                ("trace.json", {"trial": trial})]:
                (folder / name).write_text(json.dumps(value))
            entries = [{"ppq": 24, "matrix_variants": {"timing": "timing.json", "phase": "phase.json"}}]
            add_evidence_panel(page, entries, [("Fresh <test>", {"trials": [trial]})])
            html = page.read_text()
            self.assertIn("Feasible onsets", html)
            self.assertIn('"support":[3,1]', html)
            self.assertIn('"onset":[0.2,0.2,0.2,0.2,0.2]', html)
            self.assertIn('"error":[-12,0]', html)
            self.assertNotIn("Fresh <test>", html)
            with self.assertRaises(ValueError):
                add_evidence_panel(page, entries, [])


if __name__ == "__main__":
    unittest.main()
