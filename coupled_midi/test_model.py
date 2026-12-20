import unittest
from dataclasses import replace
from pathlib import Path

from coupled_midi.model import (
    attack_packets, collapse_regime, decode_note, load_coupled_models,
    note_prior_and_transition, tempo_packet,
)
from real_midi.engine import load_models, prepare_observed
from real_midi.score import Meter, Note, Score, Tempo, Track


class CoupledModelsTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.coupled = load_coupled_models()
        self.specs = load_models(root / "real_midi" / "models")

    def test_joint_attack_transitions_are_column_stochastic(self):
        states, prior, transition = note_prior_and_transition(self.specs["polyphony"], self.coupled["attack"])
        self.assertEqual(states, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertAlmostEqual(sum(prior), 1)
        for column in zip(*transition, strict=True):
            self.assertAlmostEqual(sum(column), 1)
        for old_note in range(3):
            for previous_regime in range(2):
                column = [transition[i][2 * old_note + previous_regime] for i in range(6)]
                # Conditioning on the onset regime increases attack odds.
                attack_quiet = column[2] / sum(column[::2])
                attack_opportunity = column[3] / sum(column[1::2])
                self.assertGreater(attack_opportunity, attack_quiet)

    def test_tempo_probabilities_do_not_use_hidden_values_or_source_events(self):
        piece = Score(480, 2880, (
            Note(1, 0, 60, 0, 480, 80),
            Note(1, 0, 64, 720, 960, 75),
        ), (Tempo(0, 500000), Tempo(1440, 420000), Tempo(1920, 490000)),
            (Meter(0, 4, 4),), (Track(0, "Conductor", {}), Track(1, "Piano", {0: 0})))
        case = prepare_observed(piece, self.specs, {"tempo": [[1200, 1920]]})
        meter = [{(4, 4): 1.0}] * case.pulse.size
        _, exposed, attacks = attack_packets(case, meter, self.coupled["attack"], self.specs["polyphony"])
        changed_truth = [value if visible else 250000
                         for value, visible in zip(case.tempo["truth"], case.tempo["visible"], strict=True)]
        altered_case = replace(case, tempo=case.tempo | {"truth": changed_truth})
        args = (meter, exposed, attacks, self.coupled["tempo_boundary"], self.specs["tempo"])
        candidate, packet = tempo_packet(case, *args)
        self.assertEqual((candidate, packet), tempo_packet(altered_case, *args))
        self.assertIn(490000, candidate)
        self.assertNotIn(420000, candidate)
        for column in zip(*packet["transition"], strict=True):
            self.assertAlmostEqual(sum(column), 1)

    def test_attack_can_outweigh_the_unconditioned_mode(self):
        p = [0.38, 0.04, 0.01, 0.30, 0.15, 0.12]
        policy = self.coupled["attack"]
        self.assertEqual(collapse_regime(p), [.42, .31, .27])
        self.assertEqual(decode_note(p, policy), 1)


if __name__ == "__main__":
    unittest.main()
