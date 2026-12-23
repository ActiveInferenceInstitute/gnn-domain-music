"""Regression tests for timing and note isolation in the gate comparison."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from coupled_midi.tempo_gate_benchmark import change_delay, demo, verify_note_replay
from real_midi.score import Meter, Score, Tempo


class GateBenchmarkTests(unittest.TestCase):
    def test_cut_delay_retains_negative_errors_and_excludes_unmatched(self):
        stats = change_delay({"target_changes": [
            {"masked_at_change": True, "error_ticks": -120},
            {"masked_at_change": True, "error_ticks": 240},
            {"masked_at_change": True, "error_ticks": None},
            {"masked_at_change": False, "error_ticks": 360},
        ]})
        self.assertEqual(stats, {"matched_targets": 2, "mean_signed_ticks": 60, "mae_ticks": 180})

    def test_replay_requires_same_note_evidence_but_accepts_clock_change(self):
        masked_notes = {"recovered": {"lane": [0, 1, 2]}}
        metrics = {"notes": {"attack": {"true_positive": 1}}, "onset_timing": {"ppq": 480}}
        capped = Score(480, 960, (), (Tempo(0, 500000),), (Meter(0, 4, 4),), ())
        gated = replace(capped, tempos=(Tempo(0, 600000),))
        verify_note_replay(capped, gated, {"note": masked_notes}, {"note": masked_notes}, metrics, metrics)
        with self.assertRaisesRegex(ValueError, "meter events"):
            verify_note_replay(capped, replace(gated, meters=(Meter(0, 6, 8),)),
                               {"note": masked_notes}, {"note": masked_notes}, metrics, metrics)
        with self.assertRaisesRegex(ValueError, "note grid"):
            verify_note_replay(capped, gated, {"note": masked_notes}, {"note": {}}, metrics, metrics)

    def test_demo_emits_individual_explicit_tempo_timelines_and_matrix_path(self):
        retained = Score(480, 960, (), (Tempo(0, 500000),), (), ())
        gated = replace(retained, tempos=(Tempo(0, 500000), Tempo(480, 1000000)))
        trial = {"metrics": {key: {"tempo": {"mae_bpm": 0}} for key in ("coupled", "capped", "gate")}}
        work = {"id": "test", "title": "Test", "composer": "Author", "edition": "PD", "source_page": ""}
        with TemporaryDirectory() as folder:
            output = Path(folder)
            with patch("coupled_midi.tempo_gate_benchmark.write_score", side_effect=lambda path, _: path.write_bytes(b"MThd")):
                entry = demo(output, work, [retained] * 4 + [gated], trial, {}, {"ticks": [0, 480, 960]}, False)
            self.assertEqual(entry["variants"]["capped"]["pulse_seconds"], [0, 0.5, 1.0])
            self.assertEqual(entry["variants"]["gate"]["pulse_seconds"], [0, 0.5, 1.5])
            self.assertEqual(json.loads((output / entry["matrix_trace"]).read_bytes())["ticks"], [0, 480, 960])


if __name__ == "__main__":
    unittest.main()
