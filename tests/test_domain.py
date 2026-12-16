"""Independent calculations for the score-indexed oscillator and trace boundary."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from src.gnn_ensemble_music.binding import FIXTURE, MODEL, ROOT, check_model
from src.gnn_ensemble_music.clock import json_bytes, load_config
from src.gnn_ensemble_music.coupling import Filter, History, Parameters
from src.gnn_ensemble_music.onset import Heard, View, generate_playback, observations
from src.gnn_ensemble_music.simulation import forecast, run, score, timing


def independent_scores(frames: list[dict], onsets: list[list[float]]) -> dict:
    verdicts = {}
    for name in ("fixed", "symmetric", "switching"):
        errors = []
        for frame in frames:
            beat, observer = frame["view"]["beat"], frame["view"]["player"]
            action = frame["decision"][name]
            if action["target_beat"] != beat + 1:
                raise ValueError("Forecast was scored against the wrong beat")
            for player, actual in enumerate(onsets[beat]):
                if player != observer:
                    errors.append(abs(float(action["targets_ms"][str(player)]) - actual))
        errors.sort()
        middle = (len(errors) - 1) // 2
        verdicts[name] = (len(errors), (errors[middle] + errors[len(errors) // 2]) / 2)
    return verdicts


class DomainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(FIXTURE)

    def test_hand_computed_forecast_and_score(self) -> None:
        settings = replace(Parameters.from_config(self.config), period_gain=0, phase_gain=0.5)
        history = History(2, 500.0)
        bootstrap = history.step(View(1, 1, 20.0, ()), settings)
        self.assertEqual(bootstrap[Filter.FIXED].targets_ms, {0: 520.0})
        view = View(2, 1, 520.0, (Heard(1, 0, 0.0, 120.0, None),))
        result = history.step(view, settings)
        # Projections are 1000 and 1020. The symmetric center is 1010.
        self.assertEqual(result[Filter.FIXED].targets_ms, {0: 1000.0})
        self.assertEqual(result[Filter.SYMMETRIC].targets_ms, {0: 1005.0})
        self.assertEqual(result[Filter.SYMMETRIC].correction_ms, 5.0)
        self.assertGreater(result[Filter.SWITCHING].role_probabilities[0], 0.5)
        # A two-beat, 2-voice immutable performance has two directed predictions per filter.
        exact = replace(
            self.config,
            beats=2,
            switch_beat=2,
            impulse_beat=2,
            recovery_run=1,
            innovation_bound_ms=0,
            leader_phase_ms=0,
            impulse_ms=0,
            new_period_ms=470,
        )
        world = generate_playback(exact, 17, 2)
        rows = forecast(world, exact, 2, True)
        for policy in Filter:
            self.assertEqual(score(rows, world)[policy]["median_absolute_error_ms"], 30.0)

    def test_exact_duet_and_recovery(self) -> None:
        perfect = replace(
            self.config,
            innovation_bound_ms=0,
            leader_phase_ms=0,
            impulse_ms=0,
            new_period_ms=self.config.period_ms,
        )
        world = generate_playback(perfect, 17, 2)
        self.assertEqual(timing(world, perfect)["phase_spread_ms"], [0.0] * perfect.beats)
        for record in score(forecast(world, perfect, 2, True), world).values():
            self.assertEqual(record["median_absolute_error_ms"], 0.0)
            self.assertEqual(record["mean_absolute_error_ms"], 0.0)
        reference = generate_playback(replace(self.config, impulse_ms=0), 17, 2)
        treated = generate_playback(self.config, 17, 2)
        self.assertEqual(reference.cues, treated.cues)
        for index, (base, perturbed) in enumerate(
            zip(reference.onsets_ms, treated.onsets_ms, strict=True), 1
        ):
            delta = 0 if index < self.config.impulse_beat else 60 * 0.65 ** (index - 12)
            self.assertEqual(perturbed[0], base[0])
            self.assertAlmostEqual(perturbed[1] - base[1], delta)
        self.assertEqual((treated.leader[15], treated.leader[16]), (0, 1))
        self.assertEqual(treated.pulse_ms[16] - treated.pulse_ms[15], 470.0)

    def test_translation_preserves_asynchrony_and_errors(self) -> None:
        for count in self.config.voices:
            moved = replace(self.config, start_ms=2000)
            world = generate_playback(self.config, 17, count)
            shifted = generate_playback(moved, 17, count)
            for index, (left, right) in enumerate(
                zip(world.onsets_ms, shifted.onsets_ms, strict=True)
            ):
                with self.subTest(voices=count, beat=index + 1):
                    self.assertAlmostEqual(max(left) - min(left), max(right) - min(right))
            a = forecast(world, self.config, count, True)
            b = forecast(shifted, moved, count, True)
            for left, right in zip(a, b, strict=True):
                for policy in Filter:
                    frame_a, frame_b = left["decision"][policy], right["decision"][policy]
                    for player, onset in frame_a["targets_ms"].items():
                        self.assertAlmostEqual(frame_b["targets_ms"][player] - onset, 2000)

    def test_future_mutations_keep_past_forecasts(self) -> None:
        world = generate_playback(self.config, 17, 4)
        changed = replace(
            world,
            onsets_ms=world.onsets_ms[:10]
            + tuple(tuple(value + 90 for value in row) for row in world.onsets_ms[10:]),
            leader=tuple(1 - leader for leader in world.leader),
            cues=world.cues[:10] + tuple(tuple(not cue for cue in row) for row in world.cues[10:]),
        )
        frames = forecast(world, self.config, 4, True)
        other = forecast(changed, self.config, 4, True)
        self.assertEqual(frames[:40], other[:40])
        self.assertNotEqual(frames[40:], other[40:])

    def test_due_event_boundary_ties_and_missing(self) -> None:
        world = generate_playback(
            replace(self.config, innovation_bound_ms=0, leader_phase_ms=0), 17, 2
        )
        simultaneous = list(observations(world, 2, 0, True))[:2]
        self.assertEqual([view.player for view in simultaneous], [0, 1])
        self.assertEqual([view.heard[0].player for view in simultaneous], [1, 0])
        self.assertEqual(simultaneous[0].own_ms, simultaneous[0].heard[0].delivered_ms)
        late = list(observations(world, 2, 100_000, True))
        self.assertTrue(all(not view.heard for view in late))

    def test_counterexample_rejects_hidden_or_impossible_input(self) -> None:
        parameters = Parameters.from_config(self.config)

        class Forbidden:
            @property
            def leader(self) -> int:
                raise AssertionError("Tried to access hidden leader")

        injected = {"beat": 1, "player": 0, "own_ms": 0.0, "heard": (), "leader": Forbidden()}
        with self.assertRaises(TypeError):
            View(**injected)
        with self.assertRaisesRegex(ValueError, "ordered causal View"):
            History(2, 500).step(injected, parameters)
        for future in (Heard(2, 1, 0, 0, True), Heard(1, 1, 1, 1, True)):
            with self.assertRaisesRegex(ValueError, "inadmissible"):
                View(1, 0, 0, (future,))
        with self.assertRaisesRegex(ValueError, "inadmissible"):
            View(1, 0, float("nan"), ())

    def test_allowed_observation_updates_filter_and_cues_can_be_masked(self) -> None:
        settings = Parameters.from_config(self.config)
        baseline, altered = History(2, 500.0), History(2, 500.0)
        for model in (baseline, altered):
            model.step(View(1, 0, 0, ()), settings)
        heard = Heard(1, 1, 50, 170, None)
        symmetric = Filter.SYMMETRIC
        before = baseline.step(View(2, 0, 500, (heard,)), settings)
        after = altered.step(View(2, 0, 500, (replace(heard, onset_ms=30),)), settings)
        self.assertAlmostEqual(before[symmetric].targets_ms[1] - after[symmetric].targets_ms[1], 14)
        self.assertGreater(
            after[Filter.SWITCHING].role_probabilities[1],
            before[Filter.SWITCHING].role_probabilities[1],
        )
        public, truth = run(self.config, 17)
        masked, masked_truth = run(self.config, 17, include_cues=False)
        for full, ablated in zip(truth["performances"], masked_truth["performances"], strict=True):
            self.assertEqual(full["playback"], ablated["playback"])
            self.assertEqual(full["scores"]["fixed"], ablated["scores"]["fixed"])
            self.assertEqual(full["scores"]["symmetric"], ablated["scores"]["symmetric"])
        for full, ablated in zip(public["ensembles"], masked["ensembles"], strict=True):
            for normal, hidden in zip(full["frames"], ablated["frames"], strict=True):
                self.assertEqual(
                    [event | {"cue": None} for event in normal["view"]["heard"]],
                    list(hidden["view"]["heard"]),
                )

    def test_model_binding_rejects_drift(self) -> None:
        self.assertEqual(check_model(), sha256(MODEL.read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            modified = Path(tmp) / "model.md"
            modified.write_text(
                MODEL.read_text().replace("role_prior=uniform\n", "role_prior=fixed\n")
            )
            with self.assertRaisesRegex(ValueError, "role prior"):
                check_model(modified)

    def test_cli_replay_and_independent_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = [Path(tmp) / "first.json", Path(tmp) / "second.json"]
            pairs = []
            for path in outputs:
                subprocess.run(
                    [
                        sys.executable,
                        "experiment.py",
                        "--config",
                        str(FIXTURE),
                        "--seed",
                        "17",
                        "--output",
                        str(path),
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    check=True,
                )
                public = json.loads(path.read_bytes())
                timeline = json.loads(path.with_suffix(".evaluator.json").read_bytes())
                self.assertTrue(public.pop("execution")["revision"])
                self.assertTrue(timeline.pop("execution")["revision"])
                self.assertEqual(timeline["public_sha256"], sha256(json_bytes(public)).hexdigest())
                pairs.append((public, timeline))
            self.assertEqual(json_bytes(pairs[0]), json_bytes(pairs[1]))
        public, timeline = pairs[0]
        for ensemble, truth in zip(public["ensembles"], timeline["performances"], strict=True):
            self.assertEqual(set(ensemble), {"voices", "frames", "outcome"})
            for frame in ensemble["frames"]:
                self.assertEqual(set(frame["view"]), {"beat", "player", "own_ms", "heard"})
            target = truth["playback"]["onsets_ms"]
            for key, (size, middle_error) in independent_scores(ensemble["frames"], target).items():
                score_record = truth["scores"][key]
                self.assertEqual(
                    size, (self.config.beats - 1) * ensemble["voices"] * (ensemble["voices"] - 1)
                )
                self.assertEqual(size, score_record["forecast_count"])
                self.assertEqual(middle_error, score_record["median_absolute_error_ms"])
            recovery = truth["recovery"]
            start = self.config.impulse_beat
            spreads = [max(beat) - min(beat) for beat in target]
            length = self.config.recovery_run
            expected = None
            for beat in range(start, len(spreads) + 2 - length):
                if max(spreads[beat - 1 : beat - 1 + length]) <= self.config.recovery_limit_ms:
                    expected = beat - start
                    break
            self.assertEqual(recovery["phase_spread_ms"], spreads)
            self.assertEqual(recovery["beats_to_recovery"], expected)
            self.assertEqual(recovery["censored"], expected is None)
