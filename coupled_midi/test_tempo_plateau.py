from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from coupled_midi.tempo_plateau import admissions, cut_positions, load_plateau_models, ordered_packet, read_score_rates


class TempoPlateauTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_plateau_models()["tempo_plateau"]
        self.case = SimpleNamespace(
            tempo={"visible": [True, True, False, False, False, True],
                   "truth": [750000, 750000, None, None, None, 1500000]},
            meter={"visible": [True] * 6, "truth": [(3, 4)] * 6},
            notes=SimpleNamespace(steps=4),
            pulse=SimpleNamespace(size=6, steps=2),
            cues={"lane": [0, 0, 0, 0, 1, 2, None, 0, 1, 0, 0, 0]},
        )
        self.rates = (100, 80, 68, 40)

    def test_ordered_support_and_hidden_clock_is_irrelevant(self):
        self.assertEqual(admissions(self.case, self.rates, self.spec), [(2, 5, (80, 68, 40))])
        packet = ordered_packet(self.case, 2, 5, self.spec)
        self.case.tempo["truth"][2:5] = [530000, 600000, 620000]
        self.assertEqual(admissions(self.case, self.rates, self.spec), [(2, 5, (80, 68, 40))])
        self.assertEqual(ordered_packet(self.case, 2, 5, self.spec), packet)
        self.assertEqual(packet["transition"][5][0], 0)
        self.assertEqual(packet["transition"][3][0], self.spec["advance_probability"])
        self.assertEqual(packet["likelihoods"][0], [1, 0, 0, 0, 0, 0])
        self.assertEqual(packet["likelihoods"][4][0:4], [0, 0, 0, 0])

    def test_refuses_missing_meter_blind_and_unordered_cues(self):
        self.assertEqual(admissions(self.case, (80, 40, 68), self.spec), [])
        self.assertEqual(admissions(self.case, (80, 68, 40, 80, 65, 40), self.spec), [])
        self.case.meter["truth"][-1] = (2, 4)
        self.assertEqual(admissions(self.case, self.rates, self.spec), [])
        self.case.tempo["visible"][-1] = False
        self.assertEqual(admissions(self.case, self.rates, self.spec), [])

    def test_macro_source_order_ignores_comments_and_note_offsets(self):
        source = (b'A = \\tempo 8=160\nB = { \\tempo 2=35 }\n'
                  b'{ \\A s16 \\B s1 \\tempo 4=60 } % \\tempo 4=22\n')
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cues.ly"
            path.write_bytes(source)
            digest = sha256(source).hexdigest()
            self.assertEqual(read_score_rates(path, digest), (80, 70, 60))
            with self.assertRaises(ValueError):
                read_score_rates(path, "invalid")

    def test_cut_medians_remain_ordered(self):
        posterior = [[1, 0, 0, 0, 0, 0]] * 2 + [
            [.6, 0, .1, 0, .3, 0], [.2, 0, .1, 0, .7, 0],
            [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0],
        ]
        self.assertEqual(cut_positions(posterior, 2, 5), (2, 3))


if __name__ == "__main__":
    unittest.main()
