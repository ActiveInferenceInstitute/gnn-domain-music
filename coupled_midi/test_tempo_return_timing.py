from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.tempo_return_timing import duration_packet, explicit_skip_duration, load_timing_models, read_timing_cues
from real_midi.study import sha


class ReturnTimingTests(unittest.TestCase):
    def test_explicit_note_units(self):
        self.assertEqual(explicit_skip_duration(r"s8. s16\ppp s4*3/2"), Fraction(5, 2))
        with self.assertRaises(ValueError):
            explicit_skip_duration("s4 c2 s4")

    def test_d259_duration_comes_from_the_source_line(self):
        path = Path(__file__).resolve().parent.parent / "real_midi/plateau_challenge/schubert-d259.ly"
        record = {"rates_bpm": [60, 36, 60], "duration_quarters": 1, "source_line": 352}
        self.assertEqual(read_timing_cues(path, sha(path), [record]), (((60, 36, 60), Fraction(1)),))
        with self.assertRaises(ValueError):
            read_timing_cues(path, sha(path), [record | {"duration_quarters": 2}])

    def test_duration_states_enforce_two_pulses_and_on_grid_entry_remains_soft(self):
        case = SimpleNamespace(notes=SimpleNamespace(steps=4), pulse=SimpleNamespace(steps=2, size=8), cues={})
        spec = load_timing_models()["tempo_return_timing"]
        packet = duration_packet(case, 1, 6, 2, spec)
        matrix = packet["transition"]
        self.assertEqual(matrix[4][3], 1)
        self.assertEqual(matrix[7][4], 1)
        self.assertEqual(matrix[6][7], 1)
        self.assertTrue(all(abs(sum(col) - 1) < 1e-12 for col in zip(*matrix, strict=True)))
        likelihoods = packet["likelihoods"]
        self.assertEqual(likelihoods[1][3], likelihoods[1][0])
        self.assertGreater(likelihoods[2][3], likelihoods[2][0])
        self.assertEqual(likelihoods[5][:6], [0] * 6)


if __name__ == "__main__":
    unittest.main()
