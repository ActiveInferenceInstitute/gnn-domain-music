import unittest
from dataclasses import replace

from scripts.extension import ROOT, recompute
from src.gnn_ensemble_music.binding import FIXTURE
from src.gnn_ensemble_music.clock import load_config
from src.gnn_ensemble_music.onset import generate_playback
from src.gnn_ensemble_music.simulation import forecast


class ExtensionTests(unittest.TestCase):
    def test_zero_offset_masks_a_permutation_of_hidden_labels(self):
        config = replace(load_config(FIXTURE), leader_phase_ms=0)
        original = generate_playback(config, 100, 4)
        relabelled = replace(
            original,
            leader=tuple(1 - role for role in original.leader),
            cues=tuple(tuple(not value for value in row) for row in original.cues),
        )
        self.assertEqual(
            forecast(original, config, 4, False), forecast(relabelled, config, 4, False)
        )

    def test_phase_insert_preserves_cue_and_innovation_draws(self):
        config = load_config(FIXTURE)
        early = generate_playback(config, 100, 4)
        late = generate_playback(replace(config, leader_phase_ms=6), 100, 4)
        self.assertEqual(early.cues, late.cues)
        self.assertEqual(early.pulse_ms, late.pulse_ms)
        self.assertEqual(early.leader, late.leader)
        self.assertAlmostEqual(
            late.onsets_ms[0][0] - early.onsets_ms[0][0], 12 * (1 - config.phase_retention)
        )
        self.assertEqual(early.onsets_ms[0][1:], late.onsets_ms[0][1:])

    def test_saved_evidence(self):
        self.assertEqual(recompute(), (ROOT / "evidence/extension.json").read_bytes())
