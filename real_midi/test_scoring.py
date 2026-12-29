"""Pulse-clock regressions using only synthetic numeric frames."""

import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from unittest.mock import patch

from real_midi import scoring, study


def clock(old, new, target, visible, *, ppq=384, steps=2):
    ticks = [round(i * ppq / steps) for i in range(len(visible))]
    truth = [old if t < target else new for t in ticks]
    return {
        "ticks": ticks,
        "truth": truth,
        "visible": visible,
        "observed": [old] * len(ticks),
        "recovered": truth.copy(),
        "source_events": [[0, old], [target, new]],
    }


def trial(before, after):
    visible = [True] * 16 + [before, after, True]
    return {
        "ppq": 384,
        "detail": {
            "note": {"truth": {}, "observed": {}, "recovered": {}},
            "tempo": clock(500000, 600000, 3168, visible),
            "meter": clock([4, 4], [3, 4], 3168, visible),
        },
        "targets": {"tempo": [3168], "meter": [3168]},
    }


class PulseScoringTests(unittest.TestCase):
    def test_off_grid_targets_use_the_next_frame_for_both_visibility_orders(self):
        for before, after in ((True, False), (False, True)):
            data = trial(before, after)
            original = deepcopy(data)
            result = scoring.metrics(**data)
            self.assertEqual(data, original)
            for kind in ("tempo", "meter"):
                for key in ("observed", "recovered"):
                    (change,) = result[key][kind]["target_changes"]
                    self.assertEqual(change["reference_tick"], 3168)
                    self.assertEqual(change["reference_grid_tick"], 3264)
                    self.assertEqual(change["masked_at_change"], not after)
                    self.assertEqual(change["matched_tick"], 3264 if key == "recovered" else None)
                    self.assertEqual(change["error_ticks"], 96 if key == "recovered" else None)
                    summary = scoring.pooled([{"metrics": result}], key)[kind]
                    self.assertEqual(summary["masked_change_targets"], int(not after))
                    self.assertEqual(
                        summary["masked_change_targets_matched"],
                        int(not after and key == "recovered"),
                    )

    def test_exact_grid_terminal_cap_and_rounding_at_odd_ppq(self):
        for ppq, steps, tick, expected in (
            (384, 2, 192, 192),  # exact
            (384, 2, 401, 384),  # later than the final sampled tick
            (383, 2, 192, 383),  # the first sample is nominally at 191.5
            (480, 4, 121, 240),  # an explicitly supplied finer pulse grid
        ):
            with self.subTest(ppq=ppq, tick=tick):
                detail = clock(500000, 600000, tick, [True, True, False], ppq=ppq, steps=steps)
                (change,) = scoring.target_recovery(
                    detail, "tempo", "observed", [tick], ppq, steps_per_quarter=steps
                )
                self.assertEqual(change["reference_grid_tick"], expected)
                self.assertEqual(change["masked_at_change"], expected == detail["ticks"][-1])

    def test_original_matching_and_pinned_replay_are_unchanged(self):
        detail = trial(True, False)["detail"]["tempo"]
        detail["recovered_events"] = [[0, 500000], [3167, 600000]]
        (old,) = study.target_recovery(detail, "tempo", "recovered", [3168], 384)
        (new,) = scoring.target_recovery(detail, "tempo", "recovered", [3168], 384)
        self.assertEqual(old["reference_grid_tick"], 3072)
        self.assertEqual(
            new,
            old | {"reference_frame": 17, "reference_grid_tick": 3264, "masked_at_change": True},
        )
        self.assertEqual(new["error_ticks"], -1)
        self.assertEqual(study.target_recovery(detail, "tempo", "recovered", [3168], 384), [old])

    def test_paired_statistics_score_the_delivery_frame(self):
        from coupled_midi.offquarter_statistics import summarize

        scores = scoring.metrics(**trial(True, False))
        metadata = {"candidate_starts": [17], "onset_cdf": [0.0] * 17 + [1.0], "cut_ticks": [3264]}
        row = {
            "work": "synthetic",
            "seed": 0,
            "metrics": scores,
            "observed": metadata,
            "recovered": metadata | {"supported_starts": [17]},
            "activation": {"changed_rendered_tempo": False},
        }
        report = {"provenance": {"works": [{"id": "synthetic", "ppq": 384}]}, "trials": [row]}
        result = summarize(report, arms=("observed", "recovered"))
        self.assertEqual(result["summary"]["median_probability_on_exact_onset"]["recovered"], 1.0)

    def test_paired_statistics_preserve_odd_ppq_and_reject_disagreement(self):
        from coupled_midi.offquarter_statistics import summarize

        data = trial(True, False)
        data["ppq"] = 385
        for track in ("tempo", "meter"):
            data["detail"][track]["ticks"] = [round(i * 385 / 2) for i in range(19)]
        scores = scoring.metrics(**data)
        metadata = {"candidate_starts": [17], "onset_cdf": [0.0] * 17 + [1.0], "cut_ticks": [3272]}
        row = {
            "work": "synthetic",
            "seed": 0,
            "metrics": scores,
            "observed": metadata,
            "recovered": metadata | {"supported_starts": [17]},
            "activation": {"changed_rendered_tempo": False},
        }
        report = {"provenance": {"works": [{"id": "synthetic", "ppq": 385}]}, "trials": [row]}
        (target,) = scores["recovered"]["tempo"]["target_changes"]
        self.assertEqual((target["reference_grid_tick"], target["reference_frame"]), (3272, 17))
        result = summarize(report, arms=("observed", "recovered"))
        self.assertEqual(result["summary"]["median_probability_on_exact_onset"]["recovered"], 1.0)
        target["reference_frame"] = 16
        with self.assertRaisesRegex(ValueError, "Paired reference frames differ"):
            summarize(report, arms=("observed", "recovered"))

    def test_ordered_statistics_preserve_frames_and_replay_the_legacy_clock(self):
        from coupled_midi.score_cycle_statistics import summarize

        data = trial(True, False)
        data["ppq"] = 385
        for track in ("tempo", "meter"):
            data["detail"][track]["ticks"] = [round(i * 385 / 2) for i in range(19)]
        scores = scoring.metrics(**data)
        arms = {"bar": scores["observed"], "cycle": scores["recovered"]}
        metadata = {"onset_cdf": [0.0] * 17 + [1.0]}
        cut = {
            "reference_tick": 3168,
            "bar_tick": 3272,
            "cycle_tick": 3272,
            "bar_error_ticks": 104,
            "cycle_error_ticks": 104,
        }
        row = {
            "work": "synthetic",
            "seed": 0,
            "ppq": 385,
            "ordinal_cuts": [cut],
            "metrics": arms,
            "bar": metadata,
            "cycle": metadata,
            "activation": {
                "bar_starts": [16, 17],
                "supported_starts": [17],
                "changed_rendered_tempo": False,
            },
        }
        report = {"provenance": {"works": [{"id": "synthetic"}]}, "trials": [row]}
        field = "median_probability_on_exact_onset"
        self.assertEqual(summarize(report)["summary"]["cycle"][field], 1.0)
        left, right = [metrics["tempo"]["target_changes"][0] for metrics in arms.values()]
        for invalid in (False, None, -1, 17.0):
            right["reference_frame"] = invalid
            with self.assertRaisesRegex(ValueError, "Invalid reference frame"):
                summarize(report)
        right["reference_frame"] = 16
        with self.assertRaisesRegex(ValueError, "Paired reference frames differ"):
            summarize(report)
        del right["reference_frame"]
        with self.assertRaisesRegex(ValueError, "Paired reference frames differ"):
            summarize(report)
        del left["reference_frame"]
        self.assertEqual(summarize(report)["summary"]["cycle"][field], 0.0)

    def test_numeric_entry_point_and_mismatched_clock(self):
        data = trial(True, False)
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(data))), redirect_stdout(output):
            scoring.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["schema"], "gnn-domain-music/pulse-scoring-v2")
        self.assertEqual(
            report["summary"]["recovered"]["tempo"]["masked_change_targets_matched"], 1
        )
        with self.assertRaises(ValueError):
            scoring.metrics(**data, steps_per_quarter=4)
