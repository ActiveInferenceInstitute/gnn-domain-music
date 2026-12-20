from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.bar_phase import BarCue, load_bar_model, prepare_bar_sequence, read_bar_sequence


class BarPhaseTests(unittest.TestCase):
    def test_publisher_residue_is_verified_after_named_voice_concatenation(self):
        corpus = Path(__file__).resolve().parent.parent / "real_midi/bar_phase_challenge"
        works = json.loads((corpus / "provenance.json").read_bytes())["works"]
        for row in works:
            with self.subTest(work=row["id"]):
                path = corpus / row["score_source_file"]
                digest, record = row["score_source_sha256"], row["sequence_cue"]
                cue = read_bar_sequence(path, digest, record)
                self.assertEqual((cue.bar_phase, cue.cycle), (Fraction(), Fraction(3)))
                with self.assertRaisesRegex(ValueError, "disagree"):
                    read_bar_sequence(path, digest, record | {"bar_phase_quarters": 1})

    def test_recurring_bar_aliases_survive_and_excerpt_origin_is_respected(self):
        cue = BarCue(((60, 36, 60), (Fraction(3),), Fraction()), (3, 4), Fraction(3), Fraction())
        spec = load_bar_model()
        size, begin, end = 30, 6, 24
        visible = [not begin <= t < end for t in range(size)]
        case = SimpleNamespace(
            score=SimpleNamespace(ppq=384),
            pulse=SimpleNamespace(steps=2, size=size),
            notes=SimpleNamespace(steps=4),
            cues={},
            tempo={"visible": visible, "truth": [1000000 if v else None for v in visible]},
            meter={"visible": [True]*size, "truth": [(3, 4)]*size},
        )
        baseline = prepare_bar_sequence(case, cue, spec, False, excerpt_start_tick=384*5)
        bar = prepare_bar_sequence(case, cue, spec, True, excerpt_start_tick=384*5)
        self.assertEqual(bar.local_bar_phase, 1)
        self.assertEqual(baseline.quarter_starts, [6, 8, 10, 12, 14, 16])
        self.assertEqual(bar.supported_starts, [8, 14])
        self.assertEqual(baseline.packet["transition"], bar.packet["transition"])
        self.assertNotEqual(baseline.packet["likelihoods"], bar.packet["likelihoods"])


if __name__ == "__main__":
    unittest.main()
