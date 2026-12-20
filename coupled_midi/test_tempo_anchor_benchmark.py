"""Verify matrix provenance, anchor activation and no-anchor controls."""
from types import SimpleNamespace as Value
import unittest

from coupled_midi.tempo_anchor_benchmark import activation


def fixture(masked_last=False):
    before = [[0.8, 0.2], [0.6, 0.4]]
    after = [[0.8, 0.2], [0.4, 0.6]]
    previous = {"likelihoods": [[1, 0.5], [0.2, 1]]}
    changed = {"likelihoods": [[1, 0.5], [0.4, 1]]}
    case = Value(tempo={"visible": [True, not masked_last]})
    recovery = Value(tempo=previous, reused={"posterior": before}, models=[])
    anchor = Value(tempo=changed, added_runs=[(0, 1)], reused=None, models=[changed])
    return (case, recovery, [], {"ticks": [0, 1], "state_labels": ["a", "b"],
                                  "posterior": [[[a], [b]] for a, b in before]},
            anchor, [{"posterior": after}], {"ticks": [0, 1], "state_labels": ["a", "b"],
                                            "posterior": [[[a], [b]] for a, b in after]},
            Value(tempos=(1,)), Value(tempos=(2,)))


class TempoAnchorBenchmarkTests(unittest.TestCase):
    def test_requires_a_changed_native_posterior_within_an_anchor_run(self):
        facts = activation(*fixture())
        self.assertTrue(facts["novel_native_posterior"])
        self.assertEqual(facts["changed_rows_in_anchor_runs"], [1])
        self.assertEqual(facts["new_tempo_graphs"], 1)

    def test_no_last_anchor_cannot_admit_a_run(self):
        with self.assertRaisesRegex(ValueError, "unobserved last sample"):
            activation(*fixture(masked_last=True))

    def test_no_anchor_preserves_native_and_rendered_control(self):
        case, prior, prior_fit, trace, _, _, _, old, _ = fixture(masked_last=True)
        anchor = Value(tempo=prior.tempo, added_runs=[], reused=prior.reused, models=[])
        facts = activation(case, prior, prior_fit, trace, anchor, [], trace, old, old)
        self.assertFalse(facts["novel_native_posterior"])
        self.assertTrue(facts["last_sample_unobserved"])
        self.assertFalse(facts["changed_rendered_tempo"])

    def test_rejects_matrix_that_differs_from_native(self):
        case, prior, old_fit, old_matrix, anchor, new_fit, invalid_matrix, before, after = fixture()
        invalid_matrix["posterior"][-1] = [[0.5], [0.5]]
        with self.assertRaisesRegex(ValueError, "exact native"):
            activation(case, prior, old_fit, old_matrix, anchor, new_fit, invalid_matrix, before, after)


if __name__ == "__main__":
    unittest.main()
