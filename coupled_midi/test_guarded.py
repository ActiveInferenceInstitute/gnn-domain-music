import unittest

from coupled_midi.guarded import anchoring, decode_guarded, load_guarded_models


class GuardedTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_guarded_models()["guarded_attack"]

    def test_anchors_depend_only_on_adjacent_visible_boundaries(self):
        self.assertEqual(anchoring([0, None, None, 1]), [0, 0, 0, 0])
        self.assertEqual(anchoring([1, None, None, None, 2]), [0, 1, 0.5, 1, 0])

    def test_marginal_attack_alone_is_not_an_audible_onset(self):
        rows = [[0.28, 0, 0.30, 0, 0.42, 0]] * 3
        self.assertEqual(decode_guarded([0, None, 0], rows, self.spec), [0, 0, 0])

    def test_supports_carrying_a_held_note(self):
        rows = [[0.46, 0, 0.06, 0, 0.48, 0]] * 4
        self.assertEqual(decode_guarded([1, None, None, 2], rows, self.spec), [1, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
