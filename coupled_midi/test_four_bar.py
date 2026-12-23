from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.bar_phase import BarCue
from coupled_midi.four_bar import FourBarCue, load_four_bar_model, prepare_four_bar_sequence, read_four_bar_sequence
from coupled_midi.score_cycle import CycleCue


class FourBarTests(unittest.TestCase):
    def test_publisher_proofs_and_the_alternate_two_bar_alias(self):
        corpus = Path(__file__).resolve().parent.parent / "real_midi/four_bar_challenge"
        works = json.loads((corpus / "provenance.json").read_bytes())["works"]
        for work in works:
            with self.subTest(work=work["id"]):
                path = corpus / work["score_source_file"]
                record = work["sequence_cue"]
                digest = work["score_source_sha256"]
                cue = read_four_bar_sequence(path, digest, record)
                wrong = record | {"four_bar_phase_quarters": float((cue.residue + cue.cycle.period) % cue.period)}
                with self.assertRaisesRegex(ValueError, "disagree"):
                    read_four_bar_sequence(path, digest, wrong)

    def test_filter_resolves_half_period_aliases_but_preserves_complete_period_aliases(self):
        bar = BarCue(((60, 36, 60), (Fraction(1),), Fraction()), (2, 4), Fraction(2), Fraction())
        cue = FourBarCue(CycleCue(bar, Fraction(4), Fraction()), Fraction(8), Fraction())
        spec = load_four_bar_model()
        size, begin, end = 50, 4, 44
        visible = [not begin <= i < end for i in range(size)]
        case = SimpleNamespace(
            score=SimpleNamespace(ppq=384), pulse=SimpleNamespace(steps=2, size=size),
            notes=SimpleNamespace(steps=4), cues={},
            tempo={"visible": visible, "truth": [1000000 if v else None for v in visible]},
            meter={"visible": [True] * size, "truth": [(2, 4)] * size},
        )
        prior = prepare_four_bar_sequence(case, cue, spec, False, excerpt_start_tick=0)
        constrained = prepare_four_bar_sequence(case, cue, spec, True, excerpt_start_tick=0)
        self.assertEqual(prior.cycle_starts, [8, 16, 24, 32, 40])
        self.assertEqual(constrained.supported_starts, [16, 32])
        self.assertEqual(prior.packet["transition"], constrained.packet["transition"])
        self.assertEqual(constrained.packet["likelihoods"][8][3], 0)
        self.assertGreater(constrained.packet["likelihoods"][16][3], 0)


if __name__ == "__main__":
    unittest.main()
