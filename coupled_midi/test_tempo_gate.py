import unittest
from types import SimpleNamespace
from unittest.mock import patch

from coupled_midi.tempo_gate import gated_packet, load_gate_models, matrix_trace, run_meter_status


class MeterGateTests(unittest.TestCase):
    def setUp(self):
        self.specs = load_gate_models()
        self.gate = self.specs["tempo_gate"]

    def test_unseen_reference_meter_does_not_affect_status(self):
        observed = [True, True, False, False, True, True]
        a = {"visible": observed, "truth": [(3, 8)] * 6}
        b = a | {"truth": [(3, 8), (3, 8), (15, 16), (8, 8), (3, 8), (3, 8)]}
        self.assertEqual(run_meter_status(a, 2, 4, self.gate), "stable meter")
        self.assertEqual(run_meter_status(b, 2, 4, self.gate), "stable meter")
        c = a | {"truth": a["truth"][:4] + [(4, 4), (4, 4)]}
        self.assertEqual(run_meter_status(c, 2, 4, self.gate), "meter change")

    def test_requires_two_consistent_witnessed_signatures_at_each_edge(self):
        meter = {"visible": [True, False, False, False, True, True], "truth": [(4, 4)] * 6}
        self.assertEqual(run_meter_status(meter, 2, 4, self.gate), "meter anchors unavailable")
        mixed = {"visible": [True, True, False, False, True, True],
                 "truth": [(4, 4), (2, 4), (5, 4), (5, 4), (4, 4), (4, 4)]}
        self.assertEqual(run_meter_status(mixed, 2, 4, self.gate), "meter anchors ambiguous")

    @patch("coupled_midi.tempo_gate.plateau_frames", return_value={2, 3, 4})
    @patch("coupled_midi.tempo_gate.reentry_frames", return_value={3})
    def test_only_gate_supported_rest_changes_native_emissions(self, rest, plateau):
        native = {"prior": [.5, .5], "transition": [[.8, .2], [.2, .8]],
                  "likelihoods": [[1, .7]] * 6, "emission": [[1, 1]], "cues": [None] * 6}
        mask = [True, True, False, False, True, True]
        case = SimpleNamespace(pulse=SimpleNamespace(size=6), tempo={"visible": mask},
                               meter={"visible": mask, "truth": [(4, 4)] * 4 + [(3, 4)] * 2})
        pub = SimpleNamespace(models=[native], specs={"tempo_boundary": {}})
        blocked, _, witnessed, applied = gated_packet(case, pub, self.specs["refined_tempo"], self.gate)
        self.assertIs(blocked, native)
        self.assertEqual(witnessed, {3})
        self.assertEqual(applied, set())
        case.meter["truth"] = [(4, 4)] * 6
        enabled, _, _, applied = gated_packet(case, pub, self.specs["refined_tempo"], self.gate)
        self.assertEqual(applied, {3})
        self.assertEqual(enabled["transition"], native["transition"])
        self.assertEqual(enabled["likelihoods"][:3], native["likelihoods"][:3])
        self.assertNotEqual(enabled["likelihoods"][3], native["likelihoods"][3])

    def test_trace_rows_are_native_virtual_emissions_and_regime_posteriors(self):
        pulse = SimpleNamespace(size=2, tick=lambda t: 192 * t)
        gate = SimpleNamespace(
            case=SimpleNamespace(pulse=pulse),
            published=SimpleNamespace(tempo_rates=[600000], specs={"tempo_boundary": {"regime_labels": ["steady", "change"]}}),
            tempo={"likelihoods": [[1, .4], [.5, 1]], "transition": [[.8, .2], [.2, .8]]},
            status=["stable meter", "stable meter"], witnessed={1}, applied={1},
        )
        trace = matrix_trace(gate, [[.9, .1], [.7, .3]], [.1, .3])
        self.assertEqual(trace["ticks"], [0, 192])
        self.assertEqual(trace["emission"], [[[.5, .2], [.5, .8]], [[.25, .5], [.75, .5]]])
        self.assertEqual(trace["posterior"], [[[.9], [.1]], [[.7], [.3]]])
        self.assertEqual(trace["reentry_applied"], [False, True])


if __name__ == "__main__":
    unittest.main()
