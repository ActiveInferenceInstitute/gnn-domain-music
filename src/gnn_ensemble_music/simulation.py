"""Compose independent playback, online forecasts and evaluator scoring."""

from dataclasses import asdict
from math import fsum
from statistics import median

from .clock import TIME_UNIT, Config
from .coupling import Filter, History, Parameters
from .onset import Playback, generate_playback, observations

PUBLIC = "gnn-ensemble-music/public-v1"
EVALUATOR = "gnn-ensemble-music/evaluator-v1"


def forecast(playback: Playback, config: Config, voices: int, include_cues: bool) -> list[dict]:
    settings = Parameters.from_config(config)
    history = [History(voices, settings.period_ms) for _ in range(voices)]
    return [
        {
            "view": asdict(view),
            "decision": {
                mode: asdict(row) for mode, row in history[view.player].step(view, settings).items()
            },
        }
        for view in observations(playback, voices, config.delay_ms, include_cues)
    ]


def timing(playback: Playback, config: Config) -> dict:
    spread = [max(row) - min(row) for row in playback.onsets_ms]
    length = config.recovery_run
    first = next(
        (
            i
            for i in range(config.impulse_beat - 1, len(spread) - length + 1)
            if all(value <= config.recovery_limit_ms for value in spread[i : i + length])
        ),
        None,
    )
    return {
        "phase_spread_ms": spread,
        "beats_to_recovery": None if first is None else first + 1 - config.impulse_beat,
        "confirmed_at_beat": None if first is None else first + length,
        "censored": first is None,
    }


def score(frames: list[dict], playback: Playback) -> dict:
    result = {}
    for mode in Filter:
        errors = []
        costs = []
        role_probability = []
        for frame in frames:
            decision = frame["decision"][mode]
            target = playback.onsets_ms[decision["target_beat"] - 1]
            errors.extend(
                abs(value - target[player]) for player, value in decision["targets_ms"].items()
            )
            costs.append(decision["correction_ms"])
            role = decision["role_probabilities"]
            if role is not None:
                role_probability.append(role[playback.leader[frame["view"]["beat"] - 1]])
        result[mode] = {
            "median_absolute_error_ms": median(errors),
            "mean_absolute_error_ms": fsum(errors) / len(errors),
            "mean_correction_ms": fsum(costs) / len(costs),
            "forecast_count": len(errors),
            "mean_true_role_probability": (
                fsum(role_probability) / len(role_probability) if role_probability else None
            ),
        }
    return result


def run(config: Config, seed: int, include_cues: bool = True) -> tuple[dict, dict]:
    common = {
        "seed": seed,
        "config_sha256": config.digest,
        "time_unit": TIME_UNIT,
        "cues_visible": include_cues,
    }
    public = {"schema": PUBLIC, **common, "ensembles": []}
    evaluator = {"schema": EVALUATOR, **common, "performances": []}
    for voices in config.voices:
        playback = generate_playback(config, seed, voices)
        frames = forecast(playback, config, voices, include_cues)
        public["ensembles"].append(
            {
                "voices": voices,
                "frames": frames,
                "outcome": {"status": "completed", "beats": config.beats, "frames": len(frames)},
            }
        )
        evaluator["performances"].append(
            {
                "voices": voices,
                "playback": asdict(playback),
                "scores": score(frames, playback),
                "recovery": timing(playback, config),
            }
        )
    return public, evaluator
