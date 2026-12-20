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

    def test_bar_case_compares_quarter_phase_and_native_bar_support(self):
        before = {"reference_tick": 36, "masked_at_change": True,
                  "matched_tick": 12, "error_ticks": -24}
        after = before | {"matched_tick": 36, "error_ticks": 0}
        trial = {"work": "bar-work", "seed": 11,
                 "activation": {"quarter_starts": [1, 3], "supported_starts": [3]},
                 "metrics": {"phase": {"tempo": {"target_changes": [before]}},
                             "bar": {"tempo": {"target_changes": [after]}}}}
        matrix = {"ticks": [0, 12, 24, 36, 48], "score_excursion_quarters": .5,
                  "score_rate_gap": [0, 48], "rate_labels": ["initial", "excursion", "returned"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.5, .1, .1], [.0, .2, .1]]] * 5}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            page = folder / "index.html"
            page.write_text('<html><head></head><body><main></main><script id="matrix-data"></script></body></html>')
            for name, value in [("phase.json", matrix), ("bar.json", matrix), ("trace.json", {"trial": trial})]:
                (folder / name).write_text(json.dumps(value))
            entries = [{"ppq": 24, "matrix_variants": {"phase": "phase.json", "bar": "bar.json"}}]
            add_evidence_panel(page, entries, [("Fresh", {"trials": [trial]})])
            html = page.read_text()
            self.assertIn('"arms":["phase","bar"]', html)
            self.assertIn('"labels":["Quarter-phase timing","Bar-phase timing"]', html)
            self.assertIn('"support":[2,1]', html)
            self.assertIn('"support_pulses":[[1,3],[3]]', html)
            self.assertIn('"error":[-24,0]', html)

    def test_two_bar_case_compares_bar_phase_and_native_cycle_support(self):
        before = {"reference_tick": 36, "masked_at_change": True,
                  "matched_tick": None, "error_ticks": None}
        after = before | {"matched_tick": 36, "error_ticks": 0}
        trial = {"work": "bar-work", "seed": 11,
                 "bar": {"cut_ticks": [12]}, "cycle": {"cut_ticks": [36]},
                 "activation": {"bar_starts": [1, 3], "supported_starts": [3]},
                 "metrics": {"bar": {"tempo": {"target_changes": [before]}},
                             "cycle": {"tempo": {"target_changes": [after]}}}}
        matrix = {"ticks": [0, 12, 24, 36, 48], "score_excursion_quarters": .5,
                  "score_rate_gap": [0, 48], "rate_labels": ["initial", "excursion", "returned"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.5, .1, .1], [.0, .2, .1]]] * 5}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            page = folder / "index.html"
            page.write_text('<html><head></head><body><main></main><script id="matrix-data"></script></body></html>')
            for name, value in [("phase.json", matrix), ("bar.json", matrix), ("cycle.json", matrix), ("trace.json", {"trial": trial})]:
                (folder / name).write_text(json.dumps(value))
            entries = [{"ppq": 24, "matrix_variants": {"phase": "phase.json", "bar": "bar.json", "cycle": "cycle.json"}}]
            add_evidence_panel(page, entries, [("Fresh", {"trials": [trial]})])
            html = page.read_text()
            self.assertIn('"arms":["bar","cycle"]', html)
            self.assertIn('"labels":["Bar-phase timing","Two-bar timing"]', html)
            self.assertIn('"support":[2,1]', html)
            self.assertIn('"support_pulses":[[1,3],[3]]', html)
            self.assertIn('"error":[-24,0]', html)
            self.assertIn('"threshold_error":[null,0]', html)


    def test_four_bar_case_compares_two_bar_phase_and_native_support(self):
        before = {"reference_tick": 60, "masked_at_change": True,
                  "matched_tick": None, "error_ticks": None}
        after = before | {"matched_tick": 60, "error_ticks": 0}
        trial = {"work": "bar-work", "seed": 11,
                 "cycle": {"cut_ticks": [12]}, "four_bar": {"cut_ticks": [60]},
                 "activation": {"cycle_starts": [1, 5], "supported_starts": [5]},
                 "metrics": {"cycle": {"tempo": {"target_changes": [before]}},
                             "four_bar": {"tempo": {"target_changes": [after]}}}}
        matrix = {"ticks": [0, 12, 24, 36, 48, 60, 72], "score_excursion_quarters": .5,
                  "score_rate_gap": [0, 72], "rate_labels": ["initial", "excursion", "returned"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.5, .1, .1], [.0, .2, .1]]] * 7}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            page = folder / "index.html"
            page.write_text('<html><head></head><body><main></main><script id="matrix-data"></script></body></html>')
            for name, value in [("phase.json", matrix), ("cycle.json", matrix), ("four_bar.json", matrix), ("trace.json", {"trial": trial})]:
                (folder / name).write_text(json.dumps(value))
            entries = [{"ppq": 24, "matrix_variants": {"phase": "phase.json", "cycle": "cycle.json", "four_bar": "four_bar.json"}}]
            add_evidence_panel(page, entries, [("Fresh", {"trials": [trial]})])
            html = page.read_text()
            self.assertIn('"arms":["cycle","four_bar"]', html)
            self.assertIn('"labels":["Two-bar timing","Four-bar timing"]', html)
            self.assertIn('"support":[2,1]', html)
            self.assertIn('"support_pulses":[[1,5],[5]]', html)
            self.assertIn('"error":[-48,0]', html)
            self.assertIn('"threshold_error":[null,0]', html)


    def test_eight_bar_case_prefers_the_newest_nested_pair_and_preserves_source_residue(self):
        before = {"reference_tick": 216, "masked_at_change": True,
                  "matched_tick": None, "error_ticks": None}
        after = before | {"matched_tick": 216, "error_ticks": 0}
        trial = {"work": "eight-bar-work", "seed": 12,
                 "four_bar": {"cut_ticks": [24]},
                 "eight_bar": {"cut_ticks": [216], "local_eight_bar_phase_quarters": 9, "cut_state_starts": [2]},
                 "activation": {"four_bar_starts": [1, 9], "supported_starts": [9]},
                 "metrics": {"four_bar": {"tempo": {"target_changes": [before]}},
                             "eight_bar": {"tempo": {"target_changes": [after]}}}}
        matrix = {"ticks": list(range(0, 241, 24)), "score_excursion_quarters": .5,
                  "score_rate_gap": [0, 240], "rate_labels": ["initial", "middle", "final"],
                  "regimes": ["steady", "change"],
                  "posterior": [[[.5, .1, .1], [.0, .2, .1]]] * 11}
        conditioned = matrix | {"score_eight_bar_length_quarters": 16}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            page = folder / "index.html"
            page.write_text('<html><head></head><body><main></main><script id="matrix-data"></script></body></html>')
            (folder / "trace.json").write_text(json.dumps({"trial": trial}))
            matrices = {"cycle": matrix, "four_bar": matrix, "eight_bar": conditioned}
            paths = {}
            for role, content in matrices.items():
                paths[role] = role + ".json"
                (folder / paths[role]).write_text(json.dumps(content))
            add_evidence_panel(page, [{"ppq": 24, "matrix_variants": paths}], [("Fresh", {"trials": [trial]})])
            html = page.read_text()
            self.assertIn('"arms":["four_bar","eight_bar"]', html)
            self.assertIn('"labels":["Four-bar timing","Eight-bar timing"]', html)
            self.assertIn('"support_pulses":[[1,9],[9]]', html)
            self.assertIn('"local_phase":9,"phase_period":16,"first_change_column":3', html)
            self.assertIn('"error":[-192,0]', html)
            self.assertIn('"threshold_error":[null,0]', html)


if __name__ == "__main__":
    unittest.main()
