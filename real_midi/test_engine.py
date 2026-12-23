import unittest
from pathlib import Path

from engine import load_models, prepare, prepare_observed, realize_clock, Tempo
from repair import splice_clock_gaps, splice_note_gaps
from score import Meter, Note, Score, Track


class PublicModelTests(unittest.TestCase):
    def setUp(self):
        self.specs = load_models(Path(__file__).parent / "models")
        self.score = Score(384, 1536, (
            Note(1, 0, 60, 0, 768, 86),
            Note(1, 0, 64, 192, 960, 80),
            Note(1, 0, 60, 768, 960, 75),
        ), (Tempo(0, 500000), Tempo(750, 750000)),
            (Meter(0, 4, 4), Meter(768, 6, 8)),
            (Track(0, "Conductor", {}), Track(1, "Piano", {0: 0})))

    def test_overlapping_polyphonic_lanes_and_retrigger(self):
        case = prepare(self.score, self.specs, {"tempo": [750], "meter": [768]}, "dropout", 1)
        self.assertEqual(case.truth[(1, 0, 60)][:10], [1, 2, 2, 2, 2, 2, 2, 2, 1, 2])
        self.assertEqual(case.truth[(1, 0, 64)][2:6], [1, 2, 2, 2])
        for chain in case.models:
            self.assertTrue(all(0 < max(row) <= 1 for row in chain["likelihoods"]))
            for row in zip(*chain["transition"], strict=True):
                self.assertAlmostEqual(sum(row), 1.0)

    def test_known_offgrid_clock_events_survive(self):
        case = prepare_observed(self.score, self.specs, {"notes": [[300, 590]]})
        realized = realize_clock(self.score.tempos, case.pulse, case.tempo, None, Tempo,
                                 lambda t: t.us_per_quarter)
        self.assertEqual(realized, self.score.tempos)

    def test_explicit_mask_can_include_tick_zero(self):
        case = prepare_observed(self.score, self.specs, {"tempo": [[0, 100]]})
        realized = realize_clock(self.score.tempos, case.pulse, case.tempo, None, Tempo,
                                 lambda t: t.us_per_quarter)
        self.assertFalse(case.tempo["visible"][0])
        self.assertEqual(realized[0], Tempo(0, 500000))


    def test_source_tick_gap_masks_an_attack_rounded_outside_gap(self):
        from dataclasses import replace

        extra = Note(1, 0, 67, 920, 980, 88)
        score = replace(self.score, ppq=480, notes=self.score.notes + (extra,))
        case = prepare_observed(score, self.specs, {"notes": [[850, 950]]})
        self.assertIsNone(case.cues[(1, 0, 67)][8])

    def test_benchmark_does_not_leak_exact_clock_event_from_masked_sample(self):
        from dataclasses import replace

        score = replace(self.score, tempos=(Tempo(0, 500000), Tempo(120, 750000)))
        case = prepare_observed(score, self.specs, {"tempo": [[192, 385]]})
        baseline = realize_clock(score.tempos, case.pulse, case.tempo, None, Tempo, lambda e: e.us_per_quarter)
        self.assertNotIn(Tempo(120, 750000), baseline)
        self.assertIn(Tempo(120, 750000), splice_clock_gaps(score.tempos, baseline, [[192, 385]]))

    def test_repair_splice_preserves_notes_outside_gap_with_exact_dynamics(self):
        from dataclasses import replace

        estimate = replace(self.score, notes=(Note(1, 0, 70, 300, 900, 67),))
        repaired = splice_note_gaps(self.score, estimate, [[384, 576]])
        self.assertIn(Note(1, 0, 60, 0, 384, 86), repaired.notes)
        self.assertIn(Note(1, 0, 60, 576, 768, 86), repaired.notes)
        self.assertIn(Note(1, 0, 70, 384, 576, 67), repaired.notes)
        self.assertIn(self.score.notes[-1], repaired.notes)


if __name__ == "__main__":
    unittest.main()
