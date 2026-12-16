"""Measure cue transmission and forecast accuracy under matched partner delays."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.extension import measure
from src.gnn_ensemble_music.binding import FIXTURE
from src.gnn_ensemble_music.clock import load_config
from src.gnn_ensemble_music.onset import generate_playback
from src.gnn_ensemble_music.simulation import forecast

SEEDS = tuple(range(320, 352))
DELAYS_MS = (120, 500, 1200, 20000)


def pair(playback, config, voices):
    visible = forecast(playback, config, voices, True)
    masked = forecast(playback, config, voices, False)
    heard = []
    frames_with_changed_forecasts = 0
    for a, b in zip(visible, masked, strict=True):
        if any(a["decision"][mode] != b["decision"][mode] for mode in ("fixed", "symmetric")):
            raise ArithmeticError("Cue masking affected a cue-blind filter")
        for left, right in zip(a["view"]["heard"], b["view"]["heard"], strict=True):
            if (left | {"cue": None}) != right:
                raise ArithmeticError("Cue masking changed event delivery")
            heard.append(a["view"]["beat"] - left["beat"])
        frames_with_changed_forecasts += (
            a["decision"]["switching"]["targets_ms"] != b["decision"]["switching"]["targets_ms"]
        )
    if not heard and visible != masked:
        raise ArithmeticError("An undelivered cue changed a forecast")
    score_visible = measure(visible, playback, config.switch_beat)
    score_masked = measure(masked, playback, config.switch_beat)
    return {
        "events_delivered": len(heard),
        "mean_event_age_beats": mean(heard) if heard else None,
        "frames_with_changed_forecasts": frames_with_changed_forecasts,
        "delta": {name: score_visible[name] - score_masked[name] for name in score_visible},
    }


def build():
    config = load_config(FIXTURE)
    cells = []
    for voices in config.voices:
        playbacks = {seed: generate_playback(config, seed, voices) for seed in SEEDS}
        for delay in DELAYS_MS:
            delayed = replace(config, delay_ms=delay)
            rows = [{"seed": seed, **pair(playbacks[seed], delayed, voices)} for seed in SEEDS]
            deltas = {name: [row["delta"][name] for row in rows] for name in rows[0]["delta"]}
            cells.append({
                "voices": voices,
                "delay_ms": delay,
                "worlds": rows,
                "events_delivered": sum(row["events_delivered"] for row in rows),
                "frames_with_changed_forecasts": sum(row["frames_with_changed_forecasts"] for row in rows),
                "mean_delta": {name: mean(values) for name, values in deltas.items()},
                "paired_se": {name: stdev(values) / len(values) ** 0.5
                              for name, values in deltas.items()},
            })
    interactions = {}
    for voices in config.voices:
        delivery = {cell["delay_ms"]: cell for cell in cells if cell["voices"] == voices}
        paired = list(zip(delivery[1200]["worlds"], delivery[120]["worlds"], strict=True))
        differences = {
            name: [long["delta"][name] - short["delta"][name] for long, short in paired]
            for name in paired[0][0]["delta"]
        }
        interactions[str(voices)] = {
            name: {"mean": mean(values), "se": stdev(values) / len(values) ** 0.5}
            for name, values in differences.items()
        }
    return {
        "schema": "gnn-ensemble-music/cue-delivery-v1",
        "question": "How does delaying cue-bearing partner events change the cue effect on onset and role scores?",
        "finding": "The no-delivery arm erases all role and timing differences between cue settings. "
                   "At 1200 ms versus 120 ms, role gains weaken at both sizes, while the mean absolute "
                   "onset-error gain shrinks in the duet and grows in the quartet.",
        "limitation": "Delay applies to the entire partner packet. This is an observation intervention "
                      "on fixed synthetic playback, with a common tempo and role transition.",
        "measures": {"cells": cells, "seeds": SEEDS, "phase_gain": config.phase_gain,
                     "1200_minus_120": interactions},
    }


def recompute():
    return (json.dumps(build(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


if __name__ == "__main__":
    (ROOT / "evidence/domain-check.json").write_bytes(recompute())
