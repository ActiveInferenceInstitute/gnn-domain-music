from types import SimpleNamespace as Obj
import unittest

from coupled_midi.refined_tempo import load_tempo_spec, prepare_tempo, reentry_frames


class RefinedTempoTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_tempo_spec()
        self.case = Obj(
            notes=Obj(steps=4),
            pulse=Obj(steps=2, size=6),
            active_lanes=["piano", "bass"],
            cues={"piano": [0, 0, 0, 0, 0, 0, 1, 2, 1, 2, 0, 0],
                  "bass": [None] * 12},
            tempo={"truth": [600000, 600000, 42, 99, 400000, 400000],
                   "visible": [True, True, False, False, True, True]},
        )

    def test_reentry_requires_witnessed_silence_and_witnessed_attack(self):
        self.assertEqual(reentry_frames(self.case, self.spec), {3})
        self.case.cues["piano"][4:6] = [None, None]
        self.assertEqual(reentry_frames(self.case, self.spec), set())

    def test_likelihood_changes_only_at_qualified_reentry(self):
        coupled = Obj(
            specs={"tempo_boundary": {"anchor_stability_log_tolerance": .055, "strong_anchor_log_span": .24}},
            models=[{"prior": [.5, .5], "transition": [[.8, .1], [.2, .9]], "likelihoods": [[1, 1]] * 6}],
        )
        compiled, auxiliary = prepare_tempo(self.case, coupled, self.spec)
        self.assertEqual(auxiliary.reentries, (3,))
        self.assertEqual(compiled["likelihoods"][1], [1, 1])
        self.assertEqual(compiled["likelihoods"][3][1], 1)
        self.assertLess(compiled["likelihoods"][3][0], .2)
        self.case.tempo["truth"][2:4] = [900000, 100000]
        self.assertEqual(prepare_tempo(self.case, coupled, self.spec)[0], compiled)


if __name__ == "__main__":
    unittest.main()
