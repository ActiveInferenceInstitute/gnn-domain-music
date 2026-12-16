"""Independent boundary and small-state checks for the ensemble study."""

from dataclasses import replace
from itertools import product
from math import prod
import unittest

from scripts.generative import (
    CONDITIONS, P, SPEC, Filter, correction, generate, microcase, play, recovery_at, world,
)


class EnsembleGenerativeTests(unittest.TestCase):
    def test_delayed_posterior_matches_latent_path_sum(self):
        filter_ = Filter(2, 0.25, 0.8)
        filter_.advance((), True)
        filter_.advance(({"emission": 1, "delivery": 1, "signal": 1},), True)
        got = filter_.advance(({"emission": 0, "delivery": 2, "signal": 0},), True)
        joint = [0.0, 0.0]
        for states in product(range(2), repeat=3):
            probability = 0.5 * prod(
                0.875 if left == right else 0.125 for left, right in zip(states, states[1:])
            )
            probability *= (0.8 if states[0] == 0 else 0.2) * (0.8 if states[1] == 1 else 0.2)
            joint[states[2]] += probability
        self.assertAlmostEqual(got[0], joint[0] / sum(joint))

    def test_microcase_and_bound(self):
        self.assertAlmostEqual(microcase()["emission_dated_probability"], 0.725)
        self.assertAlmostEqual(microcase()["delivery_dated_probability"], 0.8)
        self.assertAlmostEqual(microcase()["corrected_spread_ms"], 12)
        self.assertEqual(correction((-100, 100), (0.5, 0.5), 1, 15), (15, -15))

    def test_invalid_batch_is_atomic(self):
        filt = Filter(2, 0.25, 0.8)
        now = {"emission": 0, "delivery": 0, "signal": 0}
        with self.assertRaises(ValueError):
            filt.advance((now, dict(now, delivery=1)), True)
        self.assertFalse(filt.signals)
        self.assertAlmostEqual(filt.advance((now,), True)[0], .8)

    def test_rejects_reports_not_yet_released(self):
        for date_at_emission in (False, True):
            for packet in (
                {"emission": 0, "delivery": 1, "signal": 0},
                {"emission": 2, "delivery": 0, "signal": 0},
            ):
                with self.assertRaises(ValueError):
                    Filter(2, 0.25, 0.8).advance((packet,), date_at_emission)

    def test_future_hidden_changes_preserve_trace_prefix(self):
        scenario = SPEC["heldout"]
        beats = tuple(generate(50001, scenario))
        altered = beats[:10] + tuple(
            replace(beat, tempo=1 - beat.tempo, cue_signal=(beat.cue_signal + 1) % 4,
                    innovation=tuple(value + 20 for value in beat.innovation))
            for beat in beats[10:]
        )
        voices = CONDITIONS[scenario][0]
        for arm in ("fixed_playback", "delivery_control", "emission_control"):
            original, _ = play(beats, voices, arm)
            changed, _ = play(altered, voices, arm)
            self.assertEqual(original[:10], changed[:10])

    def test_actuator_and_recovery_share_the_evaluator(self):
        row = world(1001, SPEC["development"])
        self.assertEqual(row["truth"]["outcomes"]["fixed_playback"]["correction_effort_ms"], 0)
        self.assertGreater(row["truth"]["outcomes"]["emission_control"]["correction_effort_ms"], 0)
        for arm, trace in row["public"].items():
            for frame in trace:
                self.assertLessEqual(max(map(abs, frame["correction_ms"])), P["max_correction"])
                self.assertTrue(all(report["delivery"] == frame["beat"] for report in frame["released"]))
            result = row["truth"]["outcomes"][arm]
            latency = result["recovery_beats"]
            if latency is not None:
                start = P["impulse_beat"] + latency
                self.assertTrue(all(x <= P["recovery_limit"] for x in result["spreads_ms"][start:start+3]))

    def test_recovery_inclusive_and_censored(self):
        self.assertEqual(recovery_at((32, 20, 18, 19, 20), 1, 20), 0)
        self.assertIsNone(recovery_at((32, 20, 18, 22), 1, 20))
