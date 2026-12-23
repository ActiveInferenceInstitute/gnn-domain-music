from types import SimpleNamespace
import unittest

from coupled_midi.tempo_return import load_return_models, return_admissions


class ReturnTempoTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_return_models()["tempo_return"]
        self.case = SimpleNamespace(
            tempo={"visible": [True, True, False, False, False, True],
                   "truth": [1000000, 1000000, None, None, None, 1000000]},
            meter={"visible": [True] * 6, "truth": [(4, 4)] * 6},
        )

    def test_support_reads_only_visible_clock_cells(self):
        cue = (60, 36, 60)
        admission = [(2, 5, cue)]
        self.assertEqual(return_admissions(self.case, cue, self.spec), admission)
        self.case.tempo["truth"][2:5] = [330000, 888888, 123]
        self.case.meter["truth"][2:5] = [(6, 8), (7, 8), (2, 2)]
        self.assertEqual(return_admissions(self.case, cue, self.spec), admission)
        self.case.tempo["visible"][-1] = False
        self.assertEqual(return_admissions(self.case, cue, self.spec), [])

    def test_excursion_can_rise_or_fall(self):
        self.assertEqual(return_admissions(self.case, (60, 90, 60), self.spec), [(2, 5, (60, 90, 60))])
        self.assertEqual(return_admissions(self.case, (60, 62, 60), self.spec), [])
        self.assertEqual(return_admissions(self.case, (60, 40, 70), self.spec), [])
        self.assertEqual(return_admissions(self.case, (60, 36, 60, 42, 60), self.spec), [])
        self.case.meter["truth"][-1] = (3, 4)
        self.assertEqual(return_admissions(self.case, (60, 36, 60), self.spec), [])


if __name__ == "__main__":
    unittest.main()
