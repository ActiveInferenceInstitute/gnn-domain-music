import unittest

from coupled_midi.refined import decode_lane, load_attack_spec, smooth_transition, visible_transition_counts
from real_midi.engine import load_models
from pathlib import Path


class DurationTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_attack_spec()

    def test_counts_exclude_pairs_with_any_missing_state(self):
        states = [0, 1, 2, None, 1, 2, 0, None, 2]
        self.assertEqual(visible_transition_counts(states), [[0, 0, 1], [1, 0, 0], [0, 2, 0]])

    def test_transition_backoff_is_normalized(self):
        repo = Path(__file__).resolve().parents[1]
        base = load_models(repo / "real_midi" / "models")["polyphony"]["transition"]
        sparse = [[0, 0, 1], [1, 0, 0], [0, 2, 0]]
        estimated = smooth_transition(base, sparse, 5)
        self.assertGreater(estimated[2][1], base[2][1])
        for column in zip(*estimated, strict=True):
            self.assertAlmostEqual(sum(column), 1)

    def test_note_cannot_start_as_sustain_in_masked_span(self):
        cues = [0, None, None, 2, 0]
        posterior = [
            [.5, .5, 0, 0, 0, 0],
            [.1, 0, .15, .25, .15, .35],
            [.03, .02, .03, .02, .4, .5],
            [0, 0, 0, 0, .5, .5],
            [.5, .5, 0, 0, 0, 0],
        ]
        self.assertEqual(decode_lane(cues, posterior, self.spec), [0, 1, 2, 2, 0])

    def test_no_unsupported_reattack_during_sustain(self):
        cues = [1, None, None, 2]
        posterior = [[0, 0, 1, 0, 0, 0], [.1, .1, .1, .1, .3, .3],
                     [.03, .02, .02, .03, .4, .5], [0, 0, 0, 0, 1, 0]]
        self.assertEqual(decode_lane(cues, posterior, self.spec), [1, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
