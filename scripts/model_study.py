"""Separate categorical tracking from forecast correction on identical performances."""

import json
import sys
from dataclasses import replace
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gnn_ensemble_music.binding import FIXTURE  # noqa: E402
from src.gnn_ensemble_music.clock import load_config  # noqa: E402
from src.gnn_ensemble_music.onset import generate_playback  # noqa: E402
from src.gnn_ensemble_music.simulation import forecast, score  # noqa: E402

GAINS = (0.0, 0.3, 0.6, 1.0)


def brier(probabilities, leader):
    if (not 0 <= leader < len(probabilities) or not isclose(sum(probabilities), 1.0)
            or not all(0 <= p <= 1 for p in probabilities)):
        raise ValueError("invalid categorical prediction")
    return sum((p - (j == leader)) ** 2 for j, p in enumerate(probabilities))


def reweight(config, seed, voices):
    playback = generate_playback(config, seed, voices)
    contrasts = []
    losses = {}
    for gain in GAINS:
        errors = {}
        for label in ("visible", "masked"):
            frames = forecast(playback, replace(config, phase_gain=gain), voices, label == "visible")
            errors[label] = score(frames, playback)["switching"]["median_absolute_error_ms"]
            values = [brier(frame["decision"]["switching"]["role_probabilities"],
                            playback.leader[frame["view"]["beat"] - 1]) for frame in frames]
            if losses.setdefault(label, values) != values:
                raise ValueError("forecast gain changed role inference")
        contrasts.append({"gain": gain, "visible_ms": errors["visible"], "masked_ms": errors["masked"],
                          "timing_delta_ms": errors["visible"] - errors["masked"]})
    visible, masked = mean(losses["visible"]), mean(losses["masked"])
    return {"seed": seed, "voices": voices, "visible_brier": visible, "masked_brier": masked,
            "brier_delta": visible - masked, "contrasts": contrasts}


def study():
    config = load_config(FIXTURE)
    rows = [reweight(config, seed, voices) for voices in config.voices for seed in range(10)]
    summaries = {}
    for voices in config.voices:
        group = [x for x in rows if x["voices"] == voices]
        summaries[str(voices)] = {
            "mean_brier_delta": mean(x["brier_delta"] for x in group),
            "lower_brier": sum(x["brier_delta"] < 0 for x in group),
            "gains": [{"gain": gain, "median_delta_ms": median(
                x["contrasts"][i]["timing_delta_ms"] for x in group)} for i, gain in enumerate(GAINS)],
        }
    lower = sum(r["brier_delta"] < 0 for r in rows)
    return {
        "question": "Can cues improve role estimates without improving the forecasts they inform?",
        "finding": (f"Cues reduced categorical Brier loss in {lower} of {len(rows)} performances. "
                    "With correction disabled the paired onset differences vanished at both sizes."),
        "limitation": "Only the forecast gain changed. Playback, cue probabilities and delay are fixed.",
        "performances": rows, "summary": summaries,
    }


def recompute() -> bytes:
    return (json.dumps(study(), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


if __name__ == "__main__":
    (ROOT / "evidence/model-study.json").write_bytes(recompute())
