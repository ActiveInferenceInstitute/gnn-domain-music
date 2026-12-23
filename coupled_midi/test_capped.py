import unittest

from coupled_midi.capped import decode_capped, load_capped_models


class CappedAttackTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_capped_models()["capped_attack"]

    def test_no_masked_onset_even_with_strong_attack_marginal(self):
        attack = [0.01, 0.01, 0.05, 0.88, 0.02, 0.03]
        self.assertEqual(decode_capped([0, None, 0], [attack] * 3, [0, 0, 0], self.spec), [0, 0, 0])

    def test_retains_supported_proposed_attack_and_sustain(self):
        attack = [0.01, 0.01, 0.05, 0.88, 0.02, 0.03]
        sustain = [0.01, 0.01, 0.03, 0.03, 0.61, 0.31]
        self.assertEqual(decode_capped([0, None, None, 2], [attack, attack, sustain, sustain],
                                       [0, 1, 2, 2], self.spec), [0, 1, 2, 2])


if __name__ == "__main__":
    unittest.main()
