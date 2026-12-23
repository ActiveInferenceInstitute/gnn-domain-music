from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.bar_phase import BarCue
from coupled_midi.score_cycle import CycleCue, load_cycle_model, prepare_cycle_sequence, read_cycle_sequence


class ScoreCycleTests(unittest.TestCase):
    def test_verified_prefix_and_residue(self):
        corpus = Path(__file__).resolve().parent.parent / "real_midi/score_cycle_challenge"
        for work in json.loads((corpus / "provenance.json").read_bytes())["works"]:
            path = corpus / work["score_source_file"]
            record = work["sequence_cue"]
            cue = read_cycle_sequence(path, work["score_source_sha256"], record)
            self.assertEqual(cue.residue % cue.bar.cycle, cue.bar.bar_phase)
            wrong = record | {"score_cycle_phase_quarters": (cue.residue + cue.bar.cycle) % cue.period}
            with self.assertRaisesRegex(ValueError, "disagrees"):
                read_cycle_sequence(path, work["score_source_sha256"], wrong)

    def test_two_bar_aliases_remain_and_only_entry_evidence_changes(self):
        bar = BarCue(((60, 36, 60), (Fraction(3),), Fraction()), (3, 4), Fraction(3), Fraction())
        cue = CycleCue(bar, Fraction(6), Fraction(0))
        spec = load_cycle_model()
        size, begin, end = 42, 6, 36
        visible = [not begin <= i < end for i in range(size)]
        case = SimpleNamespace(
            score=SimpleNamespace(ppq=384), pulse=SimpleNamespace(steps=2, size=size),
            notes=SimpleNamespace(steps=4), cues={},
            tempo={"visible": visible, "truth": [1000000 if v else None for v in visible]},
            meter={"visible": [True]*size, "truth": [(3, 4)]*size},
        )
        older = prepare_cycle_sequence(case, cue, spec, False, excerpt_start_tick=0)
        cycle = prepare_cycle_sequence(case, cue, spec, True, excerpt_start_tick=0)
        self.assertEqual(older.bar_starts, [6, 12, 18, 24])
        self.assertEqual(cycle.supported_starts, [12, 24])
        self.assertEqual(older.packet["transition"], cycle.packet["transition"])
        self.assertEqual(cycle.packet["likelihoods"][6][3], 0)
        self.assertGreater(cycle.packet["likelihoods"][12][3], 0)


if __name__ == "__main__":
    unittest.main()
