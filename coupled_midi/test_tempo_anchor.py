from types import SimpleNamespace
import unittest

from coupled_midi.tempo_anchor import load_anchor_models, terminal_anchor_runs


class TerminalAnchorTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_anchor_models()
        self.case = SimpleNamespace(
            tempo={"visible": [True, True, False, False, True],
                   "truth": [750000, 750000, 10, 20, 1000000]},
            meter={"visible": [True] * 5, "truth": [(4, 4)] * 5},
        )

    def admit(self):
        # The attack-boundary spec is part of the published coupled stage.
        from coupled_midi.model import load_coupled_models
        return terminal_anchor_runs(self.case, load_coupled_models()["tempo_boundary"],
                                    self.spec["tempo_anchor"])

    def test_hidden_truth_cannot_supply_an_anchor(self):
        self.assertEqual(self.admit(), ([(2, 4)], []))
        self.case.tempo["truth"][2:4] = [9000000, 1]
        self.assertEqual(self.admit(), ([(2, 4)], []))
        self.case.tempo["visible"][-1] = False
        self.assertEqual(self.admit(), ([], [(2, 5)]))

    def test_unstable_or_missing_meter_rejects_anchor(self):
        self.case.meter["truth"][-1] = (3, 4)
        self.assertEqual(self.admit(), ([], []))
        self.case.meter["truth"][-1] = (4, 4)
        self.case.meter["visible"][0] = False
        self.assertEqual(self.admit(), ([], []))


if __name__ == "__main__":
    unittest.main()
