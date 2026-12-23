import unittest
from types import SimpleNamespace
from unittest.mock import patch

from coupled_midi.tempo_recovery import interior_runs, median_cut, recovery_packet


class TempoRecoveryTests(unittest.TestCase):
    @patch("coupled_midi.tempo_recovery.plateau_frames", return_value={2, 3, 4})
    def test_interior_meter_witness_already_locates_change(self, _):
        gate = SimpleNamespace(case=SimpleNamespace(tempo={"visible": [True, True, False, False, True, True]}),
                               published=SimpleNamespace(specs={"tempo_boundary": {}}),
                               status=["stable meter"] * 6, applied={3})
        self.assertEqual(interior_runs(gate), [])
        gate.applied = {4}
        self.assertEqual(interior_runs(gate), [(2, 4)])
        gate.status[2] = "meter change"
        self.assertEqual(interior_runs(gate), [])

    def test_censor_terminal_reentry_without_losing_right_rate_evidence(self):
        previous = {"prior": [.5, .5], "transition": [[.8, .2], [.2, .8]],
                    "likelihoods": [[1, .7]] * 6, "emission": [[1, 1]], "cues": [None] * 6}
        gate = SimpleNamespace(tempo=previous, published=SimpleNamespace(models=[previous]), applied={1, 4})
        spec = {"terminal_change_weight": .15}
        self.assertIs(recovery_packet(gate, {"reentry_emission_probability": [.2, .8]}, spec, []), previous)
        result = recovery_packet(gate, {"reentry_emission_probability": [.2, .8]}, spec, [(2, 4)])
        self.assertEqual(result["transition"], previous["transition"])
        self.assertAlmostEqual(result["likelihoods"][4][1], .7 * .15)
        self.assertEqual(result["likelihoods"][4][0], 1)
        self.assertAlmostEqual(result["likelihoods"][1][0], .2 / (.7 * .8))

    def test_median_ignores_last_visible_pulse(self):
        self.assertEqual(median_cut([1, .15, .30, .1, .9], 1, 4, .25), 2)
        self.assertEqual(median_cut([0, 0, 0, 0], 1, 4, .25), 2)


if __name__ == "__main__":
    unittest.main()
