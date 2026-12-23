import unittest

from coupled_midi.benchmark import assert_paired, mask_centers, tempo_false_transitions, verify_mask
from real_midi.engine import Grid
from real_midi.score import Score
from types import SimpleNamespace


class BenchmarkTests(unittest.TestCase):
    def test_asymmetric_centers_are_seeded_and_shared(self):
        score = Score(480, 3840, (), (), (), ())
        targets = {"tempo": [1200, 1820], "meter": [1200]}
        first = mask_centers(score, targets, 11)
        self.assertEqual(first, mask_centers(score, targets, 11))
        self.assertNotEqual(first, mask_centers(score, targets, 29))
        self.assertEqual(first["tempo"][0], first["meter"][0])
        self.assertTrue(all(abs(center - tick) in (120, 240)
                            for center, tick in zip(first["tempo"], targets["tempo"], strict=True)))

    def test_control_stays_visible_and_off_grid_target_is_hidden_on_both_sides(self):
        score = Score(480, 3840, (), (), (), ())
        targets = {"tempo": [1799], "meter": []}
        centers = mask_centers(score, targets, 11)
        self.assertLess(centers["meter"][0], -480)
        pulse = Grid(480, score.end, 2)

        def visibility(center):
            return [i == 0 or abs(pulse.tick(i) - center) > score.ppq for i in range(pulse.size)]

        case = SimpleNamespace(pulse=pulse, tempo={"visible": visibility(centers["tempo"][0])},
                               meter={"visible": visibility(centers["meter"][0])})
        verify_mask(case, targets)
        case.tempo["visible"][pulse.first_sample_at_or_after(1799)] = True
        with self.assertRaisesRegex(ValueError, "escaped"):
            verify_mask(case, targets)

    def test_changed_mask_is_rejected(self):
        detail = {
            "note": {"truth": {"60": [1]}, "observed": {"60": [None]}},
            "tempo": {"truth": [500000], "visible": [False], "ticks": [0]},
            "meter": {"truth": [(4, 4)], "visible": [True], "ticks": [0]},
        }
        assert_paired(detail, detail)
        changed = detail | {"tempo": detail["tempo"] | {"visible": [True]}}
        with self.assertRaisesRegex(ValueError, "tempo.visible"):
            assert_paired(detail, changed)

    def test_significant_tempo_changes_count_unmatched_in_mask(self):
        evidence = {
            "ticks": [0, 240, 480, 720, 960, 1200],
            "visible": [True, False, False, False, False, True],
            "source_events": [[0, 500000], [480, 600000]],
            "recovered_events": [[0, 500000], [480, 600000], [720, 450000], [1200, 600000]],
        }
        self.assertEqual(
            tempo_false_transitions(evidence, "recovered", 480),
            {"significant_in_mask": 2, "matched_to_reference": 1, "unmatched_in_mask": 1},
        )


if __name__ == "__main__":
    unittest.main()
