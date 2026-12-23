import json
from pathlib import Path
import unittest

from coupled_midi.offquarter_sequence import load_sequence_model, prepare_sequence, read_sequence
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from real_midi.engine import load_models
from real_midi.study import load_work


class OffquarterSequenceTests(unittest.TestCase):
    def test_multistep_publisher_cues_change_support_without_changing_transition(self):
        root = Path(__file__).resolve().parent.parent / "real_midi"
        corpus = root / "offquarter_challenge"
        spec = load_sequence_model()
        for entry in json.loads((corpus / "provenance.json").read_bytes())["works"]:
            with self.subTest(work=entry["id"]):
                score, targets = load_work(corpus, entry)
                source = corpus / entry["score_source_file"]
                digest, record = entry["score_source_sha256"], entry["sequence_cue"]
                cue = read_sequence(source, digest, record)
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    read_sequence(source, digest, record | {"phase_quarters": 0})
                plan = mask_plan(entry, score, targets, 11)
                case, _ = registered_case(entry, score, load_models(root / "models"), plan, 11)
                baseline = prepare_sequence(case, cue, spec, False)
                first = prepare_sequence(case, cue, spec, True)
                self.assertEqual(baseline.packet["transition"], first.packet["transition"])
                self.assertEqual(first.supported_starts, [15])
                self.assertEqual(baseline.candidate_starts, [14, 15])
                self.assertEqual(len(first.cut_states), len(targets["tempo"]))
                case.tempo["truth"] = [rate if visible else None for rate, visible in
                                       zip(case.tempo["truth"], case.tempo["visible"], strict=True)]
                self.assertEqual(prepare_sequence(case, cue, spec, True).packet, first.packet)


if __name__ == "__main__":
    unittest.main()
