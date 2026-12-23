"""Regenerate the manuscript's matched synthetic development pilot offline."""

import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gnn_ensemble_music.binding import FIXTURE, ROOT, check_model  # noqa: E402
from src.gnn_ensemble_music.clock import json_bytes, load_config  # noqa: E402
from src.gnn_ensemble_music.coupling import Filter  # noqa: E402
from src.gnn_ensemble_music.onset import generate_playback  # noqa: E402
from src.gnn_ensemble_music.simulation import run, timing  # noqa: E402

PILOT_SEEDS = tuple(range(10))


def panel(title: str, unit: str, labels: list[str], values: list[float], caption: str) -> dict:
    return {"title": title, "unit": unit, "labels": labels, "values": values, "caption": caption}


def build() -> dict:
    config = load_config(FIXTURE)
    controls = replace(config, impulse_ms=0)
    episodes = []
    for seed in PILOT_SEEDS:
        _, evaluation = run(config, seed)
        _, masked_evaluation = run(config, seed, include_cues=False)
        for full, masked in zip(
            evaluation["performances"], masked_evaluation["performances"], strict=True
        ):
            if full["playback"] != masked["playback"]:
                raise ValueError(
                    "cue masking changed playback: the pilot requires them equal"
                )
            size = full["voices"]
            control = generate_playback(controls, seed, size)
            episodes.append(
                {
                    "seed": seed,
                    "voices": size,
                    "scores": full["scores"],
                    "masked_scores": masked["scores"],
                    "recovery": full["recovery"],
                    "no_impulse_recovery": timing(control, controls),
                    "playback_sha256": sha256(json_bytes(full["playback"])).hexdigest(),
                }
            )

    panels = []
    summaries = {}
    for size, ensemble in ((2, "Duet"), (4, "Quartet")):
        group = [row for row in episodes if row["voices"] == size]
        errors = {
            mode: median(row["scores"][mode]["median_absolute_error_ms"] for row in group)
            for mode in Filter
        }
        deltas = [
            row["scores"]["switching"]["median_absolute_error_ms"]
            - row["scores"]["symmetric"]["median_absolute_error_ms"]
            for row in group
        ]
        summaries[ensemble] = {
            "median_performance_error_by_filter_ms": errors,
            "paired_switching_minus_symmetric_ms": deltas,
            "median_paired_switching_minus_symmetric_ms": median(deltas),
            "paired_switching_minus_symmetric_range_ms": [min(deltas), max(deltas)],
            "mean_true_role_probability_with_cues": mean(
                row["scores"]["switching"]["mean_true_role_probability"] for row in group
            ),
            "mean_true_role_probability_masked": mean(
                row["masked_scores"]["switching"]["mean_true_role_probability"] for row in group
            ),
            "mean_correction_by_filter_ms": {
                mode: mean(row["scores"][mode]["mean_correction_ms"] for row in group)
                for mode in Filter
            },
            "recovery_beats": [row["recovery"]["beats_to_recovery"] for row in group],
            "censored_count": sum(row["recovery"]["censored"] for row in group),
            "no_impulse_recovery_beats": [
                row["no_impulse_recovery"]["beats_to_recovery"] for row in group
            ],
            "forecast_count_per_policy_performance": group[0]["scores"]["fixed"]["forecast_count"],
        }
        panels.append(
            panel(
                f"{ensemble} next-onset error",
                "ms",
                ["Fixed", "Symmetric", "Switching"],
                list(errors.values()),
                f"The bars show the median of the ten {ensemble.lower()} performance medians for each filter.",
            )
        )

    panels.append(
        panel(
            "Probability on the simulated leader",
            "probability",
            [f"{name} {cue}" for name in summaries for cue in ("cues", "masked")],
            [
                row[f"mean_true_role_probability_{cue}"]
                for row in summaries.values()
                for cue in ("with_cues", "masked")
            ],
            "The switching filter assigns the simulated leader more probability when cue symbols are visible.",
        )
    )
    quartet = [row for row in episodes if row["voices"] == 4]
    beats = list(range(config.impulse_beat - 1, config.impulse_beat + 6))
    excess_spread = [
        mean(
            row["recovery"]["phase_spread_ms"][beat - 1]
            - row["no_impulse_recovery"]["phase_spread_ms"][beat - 1]
            for row in quartet
        )
        for beat in beats
    ]
    panels.append(
        panel(
            "Quartet spread due to the impulse",
            "ms",
            [f"Beat {beat}" for beat in beats],
            excess_spread,
            "The mean paired increase in quartet spread peaks at the injected onset and then decays.",
        )
    )
    demo, demo_truth = run(config, 17)
    return {
        "title": "Forecasting Onsets and Leadership in Delayed Musical Ensembles",
        "short": "Delayed Ensemble Timing",
        "question": "Can a changing leadership model improve the prediction of delayed ensemble onsets?",
        "findings": "Cue symbols improved leader probabilities, while switching had similar next-onset error to symmetric correction in this matched development pilot.",
        "limits": "The forecasts never modify simulated playback and the pilot contains no human performance data.",
        "panels": panels,
        "schema": "gnn-ensemble-music/pilot-v1",
        "unit_of_analysis": "one seeded synthetic performance at a fixed ensemble size",
        "config_sha256": config.digest,
        "model_sha256": check_model(),
        "design": {
            "seeds": PILOT_SEEDS,
            "voices": config.voices,
            "beats": config.beats,
            "period_ms": config.period_ms,
            "new_period_ms": config.new_period_ms,
            "switch_beat": config.switch_beat,
            "impulse_beat": config.impulse_beat,
            "impulse_player": config.impulse_player,
            "impulse_ms": config.impulse_ms,
            "delay_ms": config.delay_ms,
            "recovery_limit_ms": config.recovery_limit_ms,
            "recovery_run": config.recovery_run,
            "phase_retention": config.phase_retention,
        },
        "episodes": episodes,
        "summary_by_size": summaries,
        "example_seed_17": {
            "outcomes": [item["outcome"] for item in demo["ensembles"]],
            "scores": [item["scores"] for item in demo_truth["performances"]],
            "recovery": [item["recovery"] for item in demo_truth["performances"]],
        },
    }


def main() -> None:
    report = build()
    output = ROOT / "evidence" / "pilot.json"
    output.parent.mkdir(exist_ok=True)
    output.write_bytes(json_bytes(report))
    print(f"{len(report['episodes'])} matched synthetic development performances")
    for name, summary in report["summary_by_size"].items():
        print(f"{name}: {summary['median_performance_error_by_filter_ms']}")


if __name__ == "__main__":
    main()
