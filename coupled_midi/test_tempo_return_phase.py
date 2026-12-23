from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import unittest

from coupled_midi.tempo_return_phase import load_phase_models, prepare_phase, read_phase_cues
from coupled_midi.tempo_return_timing import read_timing_cues
from real_midi.study import sha


class ScorePhaseTests(unittest.TestCase):
    def test_d777_pickup_contributes_half_a_quarter_exactly_once(self):
        path = Path(__file__).resolve().parent.parent / "real_midi/return_timing_challenge/schubert-d777.ly"
        digest = sha(path)
        rates = (120, 100, 120)
        timing = read_timing_cues(path, digest, [{"rates_bpm": rates, "source_line": 817, "duration_quarters": 5}])
        proof = {"rates_bpm": rates, "source_line": 817, "voice_start_line": 787,
                 "preroll_source_line": 935, "phase_quarters": 0.5}
        self.assertEqual(read_phase_cues(path, digest, timing, [proof]), ((rates, Fraction(5), Fraction(1, 2)),))
        with self.assertRaises(ValueError):
            read_phase_cues(path, digest, timing, [proof | {"phase_quarters": 0}])

    def test_support_excludes_on_grid_onsets_and_preserves_prior_when_redundant(self):
        case = SimpleNamespace(notes=SimpleNamespace(steps=4), pulse=SimpleNamespace(steps=2, size=12), cues={})
        prior = SimpleNamespace(plateau=SimpleNamespace(case=case))
        rates = (120, 100, 120)
        spec = load_phase_models()
        phase_cue = [(rates, Fraction(1), Fraction(1, 2))]
        stage = SimpleNamespace(prior=prior, admission=(4, 8, rates, 2))
        conditioned = prepare_phase(case, stage, [], phase_cue, spec)
        self.assertEqual(conditioned.phase, Fraction(1, 2))
        self.assertEqual(conditioned.packet["likelihoods"][4][3], 0)
        self.assertGreater(conditioned.packet["likelihoods"][5][3], 0)
        only_odd = SimpleNamespace(prior=prior, admission=(5, 8, rates, 2))
        self.assertEqual(prepare_phase(case, only_odd, [], phase_cue, spec).models, [])
        self.assertEqual(prepare_phase(case, stage, [], [], spec).models, [])


if __name__ == "__main__":
    unittest.main()
