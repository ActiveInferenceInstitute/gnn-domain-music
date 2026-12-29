"""Descriptive phase-ablation statistics in score units, with explicit denominators."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

ARMS = ("timing", "phase")


def metrics(errors):
    present = [error for error in errors if error is not None]
    return {
        "targets": len(errors),
        "matched": len(present),
        "missing": len(errors) - len(present),
        "exact": sum(error == 0 for error in present),
        "within_0_125_quarters": sum(abs(error) <= 0.125 for error in present),
        "within_0_25_quarters": sum(abs(error) <= 0.25 for error in present),
        "within_0_5_quarters": sum(abs(error) <= 0.5 for error in present),
        "conditional_mae_quarters": mean(map(abs, present)) if present else None,
        "signed_mean_quarters": mean(present) if present else None,
    }


def paired(errors, arms=ARMS):
    common = [(abs(a), abs(b)) for a, b in errors if a is not None and b is not None]
    deltas = [a - b for a, b in common]
    return {
        "common": len(common),
        f"mae_{arms[0]}_quarters": mean(a for a, _ in common) if common else None,
        f"mae_{arms[1]}_quarters": mean(b for _, b in common) if common else None,
        "median_absolute_error_reduction_quarters": median(deltas) if deltas else None,
        "improved": sum(x > 0 for x in deltas),
        "tied": sum(x == 0 for x in deltas),
        "worse": sum(x < 0 for x in deltas),
    }


def paired_frame(a, b, ppq, legacy_tick):
    """Use the exact pulse index for new scores and the original clock for v1."""
    if "reference_frame" not in a and "reference_frame" not in b:
        return a[legacy_tick] * 2 // ppq
    if "reference_frame" not in a or "reference_frame" not in b:
        raise ValueError("Paired reference frames differ")
    for target in (a, b):
        frame = target["reference_frame"]
        if type(frame) is not int or frame < 0:
            raise ValueError("Invalid reference frame")
    if a["reference_frame"] != b["reference_frame"]:
        raise ValueError("Paired reference frames differ")
    return a["reference_frame"]


def probability_score(metadata, target_frame, candidates=None):
    """Score the onset CDF on the same baseline candidate grid for each arm."""
    if candidates is None:
        candidates = metadata["candidate_starts"]
    if target_frame not in candidates:
        raise ValueError("Reference onset is outside the registered candidate grid")
    cdf = metadata["onset_cdf"]
    return {
        "probability_on_exact_onset": max(0.0, cdf[target_frame] - (cdf[target_frame - 1] if target_frame else 0)),
        "mean_cdf_squared_error": mean((cdf[i] - (i >= target_frame)) ** 2 for i in candidates),
    }


def summarize(report, arms=ARMS):
    baseline, conditioned = arms
    works = {row["id"]: row for row in report["provenance"]["works"]}
    rows, mask_rows = [], []
    for trial in report["trials"]:
        ident, seed = trial["work"], trial["seed"]
        ppq = works[ident]["ppq"]
        targets = {key: trial["metrics"][key]["tempo"]["target_changes"] for key in arms}
        current = []
        for ordinal, (a, b) in enumerate(zip(*(targets[key] for key in arms), strict=True), 1):
            if (a["reference_tick"], a["masked_at_change"]) != (b["reference_tick"], b["masked_at_change"]):
                raise ValueError("Paired target identity changed")
            if not a["masked_at_change"]:
                continue
            errors = [item["error_ticks"] / ppq if item["error_ticks"] is not None else None for item in (a, b)]
            current.append({
                "work": ident, "seed": seed, "cut": ordinal, "reference_tick": a["reference_tick"],
                "ppq": ppq, f"{baseline}_tick": a["matched_tick"], f"{conditioned}_tick": b["matched_tick"],
                f"{baseline}_error_quarters": errors[0], f"{conditioned}_error_quarters": errors[1],
            })
        if not current:
            raise ValueError("An evaluated score mask has no tempo targets")
        rows.extend(current)
        grid = paired_frame(
            targets[baseline][0], targets[conditioned][0], ppq, "reference_grid_tick"
        )
        before = trial[baseline]
        after = trial[conditioned]
        evaluation_grid = before.get("quarter_starts", before["candidate_starts"])
        if evaluation_grid != after.get("quarter_starts", after["candidate_starts"]):
            raise ValueError("Conditioning changed the paired scoring grid")
        scores = {key: probability_score(trial[key], grid, evaluation_grid) for key in arms}
        mask_rows.append({
            "work": ident, "seed": seed, "targets": len(current),
            **{f"{key}_all_exact": all(row[f"{key}_error_quarters"] == 0 for row in current) for key in arms},
            f"{baseline}_cut_ticks": before["cut_ticks"], f"{conditioned}_cut_ticks": after["cut_ticks"],
            "candidate_count": len(evaluation_grid),
            f"{conditioned}_support_count": len(after["supported_starts"]),
            "changed_rendered_tempo": trial["activation"]["changed_rendered_tempo"],
            "onset_posterior": scores,
        })

    def group(cuts, masks):
        pairs = [(row[f"{baseline}_error_quarters"], row[f"{conditioned}_error_quarters"]) for row in cuts]
        return {
            **{key: metrics([row[key + "_error_quarters"] for row in cuts]) for key in arms},
            "paired": paired(pairs, arms),
            "masks": len(masks),
            "all_cuts_exact_masks": {key: sum(row[key + "_all_exact"] for row in masks) for key in arms},
            "median_probability_on_exact_onset": {
                key: median(m["onset_posterior"][key]["probability_on_exact_onset"] for m in masks) for key in arms
            },
            "mean_onset_cdf_squared_error": {
                key: mean(m["onset_posterior"][key]["mean_cdf_squared_error"] for m in masks) for key in arms
            },
        }

    by_work = {ident: group([r for r in rows if r["work"] == ident],
                            [r for r in mask_rows if r["work"] == ident]) for ident in works}
    macro = {}
    for key in arms:
        pieces = [entry[key]["conditional_mae_quarters"] for entry in by_work.values()]
        macro[key] = mean(pieces) if all(piece is not None for piece in pieces) else None
    return {"summary": group(rows, mask_rows), "work_macro_conditional_mae_quarters": macro,
            "per_work": by_work, "cut_rows": rows, "mask_rows": mask_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads(args.benchmark.read_bytes())
    arms = ("phase", "bar") if report.get("schema") == "gnn-domain-music/bar-phase-sequence-v1" else ARMS
    stats = summarize(report, arms)
    args.directory.mkdir(exist_ok=True, parents=True)
    (args.directory / "statistics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    with (args.directory / "cut-errors.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(stats["cut_rows"][0]))
        writer.writeheader()
        writer.writerows(stats["cut_rows"])


if __name__ == "__main__":
    main()
