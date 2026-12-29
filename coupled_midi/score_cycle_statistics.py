"""All-target ordered errors for full-bar timing ambiguity, alongside event matches."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from coupled_midi.offquarter_statistics import paired, paired_frame, probability_score

ARMS = ("bar", "cycle")


def summarize(report):
    arms = {
        "gnn-domain-music/four-bar-sequence-v1": ("cycle", "four_bar"),
        "gnn-domain-music/eight-bar-sequence-v1": ("four_bar", "eight_bar"),
    }.get(report.get("schema"), ARMS)
    baseline, conditioned = arms
    works = {row["id"]: row for row in report["provenance"]["works"]}
    rows, masks = [], []
    for trial in report["trials"]:
        ident, seed, ppq = trial["work"], trial["seed"], trial["ppq"]
        cuts = trial["ordinal_cuts"]
        paired_targets = [trial["metrics"][key]["tempo"]["target_changes"] for key in arms]
        current = []
        for index, (cut, a, b) in enumerate(zip(cuts, *paired_targets, strict=True), 1):
            reference = cut["reference_tick"]
            if a["reference_tick"] != reference or b["reference_tick"] != reference:
                raise ValueError("Ordered cut is not aligned to the registered reference")
            current.append({
                "work": ident, "seed": seed, "cut": index, "reference_tick": reference, "ppq": ppq,
                **{key + "_tick": cut[key + "_tick"] for key in arms},
                **{key + "_error_quarters": cut[key + "_error_ticks"] / ppq for key in arms},
                f"{baseline}_tolerance_match": a["matched_tick"] is not None,
                f"{conditioned}_tolerance_match": b["matched_tick"] is not None,
            })
        if not current:
            raise ValueError("Every score-cycle mask must register ordered targets")
        rows.extend(current)
        target_frame = paired_frame(
            paired_targets[0][0], paired_targets[1][0], ppq, "reference_tick"
        )
        candidates = trial["activation"][f"{baseline}_starts"]
        masks.append({
            "work": ident, "seed": seed, "targets": len(current),
            **{key + "_all_exact": all(row[key + "_error_quarters"] == 0 for row in current) for key in arms},
            f"{baseline}_candidates": candidates, f"{conditioned}_candidates": trial["activation"]["supported_starts"],
            "changed_rendered_tempo": trial["activation"]["changed_rendered_tempo"],
            "onset_posterior": {key: probability_score(trial[key], target_frame, candidates) for key in arms},
        })

    def group(cuts, enrolled):
        errors = [(row[f"{baseline}_error_quarters"], row[f"{conditioned}_error_quarters"]) for row in cuts]
        by_arm = {}
        for key in arms:
            values = [row[key + "_error_quarters"] for row in cuts]
            by_arm[key] = {
                "targets": len(values), "exact": sum(x == 0 for x in values),
                "ordered_mae_quarters": mean(map(abs, values)), "signed_mean_quarters": mean(values),
                "tolerance_matched": sum(row[key + "_tolerance_match"] for row in cuts),
                "all_exact_masks": sum(mask[key + "_all_exact"] for mask in enrolled),
                "median_probability_on_exact_onset": median(
                    mask["onset_posterior"][key]["probability_on_exact_onset"] for mask in enrolled),
                "mean_onset_cdf_squared_error": mean(
                    mask["onset_posterior"][key]["mean_cdf_squared_error"] for mask in enrolled),
            }
        return by_arm | {"paired_ordinal": paired(errors, arms), "masks": len(enrolled)}

    per_work = {key: group([row for row in rows if row["work"] == key],
                           [mask for mask in masks if mask["work"] == key]) for key in works}
    return {
        "summary": group(rows, masks), "per_work": per_work,
        "work_macro_ordered_mae_quarters": {
            key: mean(group[key]["ordered_mae_quarters"] for group in per_work.values()) for key in arms
        },
        "cut_rows": rows, "mask_rows": masks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    data = summarize(json.loads(args.benchmark.read_bytes()))
    args.directory.mkdir(exist_ok=True, parents=True)
    (args.directory / "statistics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (args.directory / "cut-errors.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(data["cut_rows"][0]))
        writer.writeheader()
        writer.writerows(data["cut_rows"])


if __name__ == "__main__":
    main()
