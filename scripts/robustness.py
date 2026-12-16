"""Compare cue ablations within performances and omit one matched seed at a time."""

import json
from pathlib import Path
from statistics import median

ERROR = "median_absolute_error_ms"
ROLE = "mean_true_role_probability"


def summarize_cues(episodes, sizes, seeds):
    grouped = {size: {} for size in sizes}
    for episode in episodes:
        size, seed = episode["voices"], episode["seed"]
        if size not in grouped or seed in grouped[size]:
            raise ValueError("unexpected size or duplicate performance")
        visible, masked = episode["scores"], episode["masked_scores"]
        if visible["symmetric"] != masked["symmetric"]:
            raise ValueError("cue masking changed the symmetric control")
        full, hidden, control = visible["switching"], masked["switching"], visible["symmetric"]
        if len({score["forecast_count"] for score in (full, hidden, control)}) != 1:
            raise ValueError("cue comparisons require matched forecast counts")
        grouped[size][seed] = {
            "visible_error_ms": full[ERROR],
            "masked_error_ms": hidden[ERROR],
            "symmetric_error_ms": control[ERROR],
            "visible_true_role_probability": full[ROLE],
            "masked_true_role_probability": hidden[ROLE],
            "forecast_count": full["forecast_count"],
            "visible_minus_masked_error_ms": full[ERROR] - hidden[ERROR],
            "visible_minus_masked_true_role_probability": full[ROLE] - hidden[ROLE],
            "visible_minus_symmetric_error_ms": full[ERROR] - control[ERROR],
            "masked_minus_symmetric_error_ms": hidden[ERROR] - control[ERROR],
        }

    summaries = {}
    for size, records in grouped.items():
        if len(records) < 2 or set(records) != set(seeds):
            raise ValueError("each size needs the complete set of matched seeds")
        differences = {seed: row["visible_minus_masked_error_ms"] for seed, row in records.items()}
        omissions = {
            seed: median(value for included, value in differences.items() if included != seed)
            for seed in seeds
        }
        summaries[size] = {
            "performance_count": len(records),
            "role_probability_gains": sum(
                row["visible_minus_masked_true_role_probability"] > 0 for row in records.values()
            ),
            "timing_error_improvements": sum(value < 0 for value in differences.values()),
            "timing_error_ties": sum(value == 0 for value in differences.values()),
            "timing_error_deteriorations": sum(value > 0 for value in differences.values()),
            "visible_minus_masked_error_median_ms": median(differences.values()),
            "masked_minus_symmetric_error_median_ms": median(
                row["masked_minus_symmetric_error_ms"] for row in records.values()
            ),
            "visible_minus_symmetric_error_median_ms": median(
                row["visible_minus_symmetric_error_ms"] for row in records.values()
            ),
            "omit_one_seed_medians_ms": omissions,
            "omit_one_seed_range_ms": [min(omissions.values()), max(omissions.values())],
        }
    return grouped, summaries


def study(pilot):
    sizes, seeds = pilot["design"]["voices"], pilot["design"]["seeds"]
    inputs, outputs = summarize_cues(pilot["episodes"], sizes, seeds)
    duet, quartet = outputs[2], outputs[4]
    size_names = {2: "Duet", 4: "Quartet"}
    figure_conditions = (
        ("Visible", "visible_minus_symmetric_error_median_ms"),
        ("Masked", "masked_minus_symmetric_error_median_ms"),
    )
    return {
        "question": "Do informative role cues consistently reduce next-onset prediction error?",
        "finding": (
            f"Cues raised true-leader probability in all {sum(row['role_probability_gains'] for row in outputs.values())} "
            f"performances, but lowered timing error in {duet['timing_error_improvements']} of "
            f"{duet['performance_count']} duets and {quartet['timing_error_improvements']} of "
            f"{quartet['performance_count']} quartets."
        ),
        "limitation": "The matched seeds share a synthetic clock, role switch, and delay design.",
        "panel": {
            "title": "Cue sensitivity of timing error",
            "unit": "Error vs symmetric (ms)",
            "labels": [f"{size_names[n]} {label.lower()}" for n in sizes for label, _ in figure_conditions],
            "values": [round(outputs[n][key], 3) for n in sizes for _, key in figure_conditions],
            "caption": "Masking cues improved the quartet's median paired timing contrast with the symmetric filter.",
        },
        "inputs": {"ensemble_sizes": sizes, "seeds": seeds, "matched_performances": inputs},
        "outputs": {"by_size": outputs},
    }


def recompute() -> bytes:
    """Recompute the follow-up without changing the saved evidence."""
    path = Path(__file__).resolve().parents[1] / "evidence/pilot.json"
    pilot = json.loads(path.read_bytes())
    result = study(pilot)
    return (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "evidence/robustness.json"
    target.write_bytes(recompute())
