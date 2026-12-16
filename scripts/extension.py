"""Vary the leader's phase offset independently of cue availability."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gnn_ensemble_music.binding import FIXTURE  # noqa: E402
from src.gnn_ensemble_music.clock import load_config  # noqa: E402
from src.gnn_ensemble_music.onset import generate_playback  # noqa: E402
from src.gnn_ensemble_music.simulation import forecast  # noqa: E402

SEEDS = range(100, 132)
OFFSETS = (-6.0, 0.0, 6.0)


def measure(frames, playback, switch_beat):
    errors = []
    near = []
    brier = []
    for frame in frames:
        decision = frame["decision"]["switching"]
        beat = frame["view"]["beat"]
        role = playback.leader[beat - 1]
        brier.append(
            sum(
                (p - (player == role)) ** 2
                for player, p in enumerate(decision["role_probabilities"])
            )
        )
        target = playback.onsets_ms[decision["target_beat"] - 1]
        loss = [abs(value - target[player]) for player, value in decision["targets_ms"].items()]
        errors.extend(loss)
        if switch_beat - 1 <= beat <= switch_beat + 2:
            near.extend(loss)
    return {"brier": mean(brier), "mae_ms": mean(errors), "handover_mae_ms": mean(near)}


def pair(config, seed, voices):
    playback = generate_playback(config, seed, voices)
    visible = forecast(playback, config, voices, True)
    masked = forecast(playback, config, voices, False)
    for left, right in zip(visible, masked, strict=True):
        if (
            left["decision"]["symmetric"] != right["decision"]["symmetric"]
            or left["decision"]["fixed"] != right["decision"]["fixed"]
        ):
            raise ValueError("Cue masking changed a control forecast")
    arms = {
        key: measure(frames, playback, config.switch_beat)
        for key, frames in (("visible", visible), ("masked", masked))
    }
    return {
        "seed": seed,
        "arms": arms,
        "delta": {key: arms["visible"][key] - arms["masked"][key] for key in arms["visible"]},
    }


def interval(values):
    rng = Random(1159)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [estimates[49], estimates[1949]]


def study():
    config = load_config(FIXTURE)
    series = []
    for voices in config.voices:
        for offset in OFFSETS:
            scenario = replace(config, leader_phase_ms=offset)
            rows = [pair(scenario, seed, voices) for seed in SEEDS]
            values = {key: [row["delta"][key] for row in rows] for key in rows[0]["delta"]}
            series.append(
                {
                    "voices": voices,
                    "offset_ms": offset,
                    "rows": rows,
                    "mean_delta": {key: mean(data) for key, data in values.items()},
                    "paired_bootstrap_95": {key: interval(data) for key, data in values.items()},
                    "role_better_count": sum(value < 0 for value in values["brier"]),
                    "timing_better_count": sum(value < 0 for value in values["mae_ms"]),
                }
            )
    interactions = {}
    for voices in config.voices:
        by_offset = {row["offset_ms"]: row for row in series if row["voices"] == voices}
        differences = [
            right["delta"]["mae_ms"] - left["delta"]["mae_ms"]
            for left, right in zip(by_offset[-6]["rows"], by_offset[6]["rows"], strict=True)
        ]
        interactions[voices] = {
            "late_minus_early_cue_effect_ms": mean(differences),
            "paired_bootstrap_95": interval(differences),
        }
    quartet = [row for row in series if row["voices"] == 4]
    return {
        "schema": "gnn-ensemble-music/role-offset-extension-v1",
        "analysis": "Cue visible minus masked within playback, crossed with a signed generative role offset.",
        "phase_gain": config.phase_gain,
        "partner_delay_ms": config.delay_ms,
        "series": series,
        "interactions": interactions,
        "plot": {
            "title": "Quartet onset error under cue visibility",
            "unit": "mean difference in absolute error (ms)",
            "labels": [f"{row['offset_ms']:+g} ms" for row in quartet],
            "values": [row["mean_delta"]["mae_ms"] for row in quartet],
            "caption": "Visible minus masked cue error. Labels show the phase target of the generated leader "
            "relative to followers. Positive values indicate higher error with cues.",
        },
    }


def recompute():
    return (json.dumps(study(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    (ROOT / "evidence/extension.json").write_bytes(recompute())
