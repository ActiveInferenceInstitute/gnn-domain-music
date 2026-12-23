from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.bar_phase import BarCue
from coupled_midi.eight_bar import (
    EightBarCue, load_eight_bar_model, prepare_eight_bar_sequence, read_eight_bar_sequence,
)
from coupled_midi.four_bar import FourBarCue
from coupled_midi.score_cycle import CycleCue


class EightBarTests(unittest.TestCase):
    def test_publisher_proofs_reject_the_other_eight_bar_half(self):
        corpus = Path(__file__).resolve().parent.parent / "real_midi/eight_bar_challenge"
        for row in json.loads((corpus / "provenance.json").read_bytes())["works"]:
            with self.subTest(work=row["id"]):
                path = corpus / row["score_source_file"]
                record = row["sequence_cue"]
                cue = read_eight_bar_sequence(path, row["score_source_sha256"], record)
                wrong_half = (cue.residue + cue.four_bar.period) % cue.period
                with self.assertRaisesRegex(ValueError, "disagrees"):
                    read_eight_bar_sequence(path, row["score_source_sha256"],
                                            record | {"eight_bar_phase_quarters": str(wrong_half)})
                with self.assertRaises(ValueError):
                    read_eight_bar_sequence(path, "0" * 64, record)

    def setUp(self):
        bar = BarCue(((60, 36, 60), (Fraction(1),), Fraction()), (2, 4), Fraction(2), Fraction())
        four_bar = FourBarCue(CycleCue(bar, Fraction(4), Fraction()), Fraction(8), Fraction())
        self.cue = EightBarCue(four_bar, Fraction(16), Fraction())
        size, begin, end = 110, 4, 104
        visible = [not begin <= i < end for i in range(size)]
        self.case = SimpleNamespace(
            score=SimpleNamespace(ppq=384), pulse=SimpleNamespace(steps=2, size=size),
            notes=SimpleNamespace(steps=4), cues={},
            tempo={"visible": visible, "truth": [1000000] * size},
            meter={"visible": [True] * size, "truth": [(2, 4)] * size},
        )
        self.spec = load_eight_bar_model()

    def prepare(self, use, *, case=None, cue=None, origin=0):
        return prepare_eight_bar_sequence(case or self.case, cue or self.cue, self.spec, use,
                                          excerpt_start_tick=origin)

    def test_only_first_entry_changes_and_full_period_aliases_remain(self):
        prior = self.prepare(False)
        conditioned = self.prepare(True)
        self.assertEqual(prior.supported_starts, [16, 32, 48, 64, 80, 96])
        self.assertEqual(conditioned.supported_starts, [32, 64, 96])
        self.assertEqual(prior.packet["prior"], conditioned.packet["prior"])
        self.assertEqual(prior.packet["transition"], conditioned.packet["transition"])
        self.assertEqual(
            [(t, k) for t, (before, after) in enumerate(zip(prior.packet["likelihoods"],
                                                           conditioned.packet["likelihoods"], strict=True))
             for k, (a, b) in enumerate(zip(before, after, strict=True)) if a != b],
            [(16, 3), (48, 3), (80, 3)],
        )

    def test_excerpt_origin_and_inconsistent_parent_residue(self):
        self.assertEqual(self.prepare(True, origin=384).supported_starts, [30, 62, 94])
        invalid = self.prepare(True, cue=replace(self.cue, residue=Fraction(1)))
        self.assertFalse(invalid.eight_bar_applied)
        self.assertEqual(invalid.packet, self.prepare(False).packet)

    def test_hidden_clock_truth_does_not_reach_the_native_packet(self):
        poisoned = deepcopy(self.case)
        for key in ("tempo", "meter"):
            channel = getattr(poisoned, key)
            channel["truth"] = [truth if seen else None for truth, seen in zip(channel["truth"],
                                                                             channel["visible"], strict=True)]
        self.assertEqual(self.prepare(True).packet, self.prepare(True, case=poisoned).packet)


if __name__ == "__main__":
    unittest.main()
