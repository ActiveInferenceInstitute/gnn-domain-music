"""Test structural activation and separate aligned model matrix outputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from coupled_midi.tempo_recovery_benchmark import activation_facts, demo
from real_midi.score import Score, Tempo


class RecoveryBenchmarkTests(unittest.TestCase):
    @staticmethod
    def evidence_pair():
        capped_graph = {"likelihoods": [[1.0, 0.3], [0.2, 1.0]]}
        previous_graph = {"likelihoods": [[1.0, 0.5], [0.2, 1.0]]}
        recovery_graph = {"likelihoods": [[1.0, 0.5], [0.4, 1.0]]}
        capped = [[0.8, 0.2], [0.3, 0.7]]
        old = [[0.7, 0.3], [0.3, 0.7]]
        new = [[0.7, 0.3], [0.4, 0.6]]
        gate_case = SimpleNamespace(
            witnessed={0}, applied=set(), tempo=previous_graph, models=[],
            reused={"posterior": old}, source="published tempo graph",
        )
        recovery_case = SimpleNamespace(tempo=recovery_graph, models=[recovery_graph])
        detail = {"recovery": {"suppressed_reentry_frames": [0], "terminal_reentry_frames": [1]}}
        old_trace = {"posterior": [[[a], [b]] for a, b in old]}
        new_trace = {"posterior": [[[a], [b]] for a, b in new]}
        return capped_graph, capped, gate_case, [], old_trace, recovery_case, [{"posterior": new}], detail, new_trace

    def test_reused_native_gate_still_activates_when_packet_changes(self):
        facts = activation_facts(*self.evidence_pair())
        self.assertTrue(facts["active"])
        self.assertTrue(facts["novel_to_gate"])
        self.assertEqual(facts["suppressed_frames_in_gate_packet"], [0])
        self.assertEqual(facts["terminal_frames_in_recovery_packet"], [1])
        self.assertEqual(facts["gate_native_tempo_graphs"], 0)
        self.assertEqual(facts["recovery_native_tempo_graphs"], 1)

    def test_matrix_cannot_claim_a_non_native_new_posterior(self):
        inputs = self.evidence_pair()[:-1] + ({"posterior": [[[0.5], [0.5]], [[0.5], [0.5]]]},)
        with self.assertRaisesRegex(ValueError, "exact native"):
            activation_facts(*inputs)

    def test_export_preserves_both_matrices_and_six_audition_maps(self):
        normal = Score(480, 960, (), (Tempo(0, 500000),), (), ())
        slow = Score(480, 960, (), (Tempo(0, 1000000),), (), ())
        trial = {"metrics": {key: {"tempo": {"mae_bpm": 0}}
                             for key in ("coupled", "capped", "gate", "recovery")}}
        work = {"id": "demo", "title": "Demo", "composer": "Author", "edition": "PD", "source_page": ""}
        new = {"ticks": [0, 480, 960], "marker": "new"}
        old = {"ticks": [0, 480, 960], "marker": "old"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("coupled_midi.tempo_recovery_benchmark.write_score",
                       side_effect=lambda path, _: path.write_bytes(b"MThd")):
                entry = demo(root, work, (normal,) * 5 + (slow,), trial, {}, new, old, False)
            self.assertEqual(len(entry["variants"]), 6)
            self.assertEqual(entry["variants"]["gate"]["pulse_seconds"], [0, 0.5, 1.0])
            self.assertEqual(entry["variants"]["recovery"]["pulse_seconds"], [0, 1.0, 2.0])
            self.assertEqual(json.loads((root / entry["matrix_variants"]["gate"]).read_bytes()), old)
            self.assertEqual(json.loads((root / entry["matrix_variants"]["recovery"]).read_bytes()), new)


if __name__ == "__main__":
    unittest.main()
