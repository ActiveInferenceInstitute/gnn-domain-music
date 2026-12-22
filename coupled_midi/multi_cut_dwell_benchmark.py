"""Benchmark multi-cut uncertain-dwell state graphs on 3+ cut excursions."""

import argparse
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE
from coupled_midi.flat_prior_benchmark import _load_study_items, infer_semi_markov_batch
from coupled_midi.multi_cut_dwell import (
    load_multi_cut_model, prepare_multi_cut_dwell_stage, summarize_multi_cut_dwell,
)
from coupled_midi.tempo_gate import HERE
from real_midi.engine import load_models
from real_midi.study import parse_seeds, save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "multi-cut-protocol.json"

# Declared per-stage candidate dwell grids (quarters); true published dwell is inside each grid.
MULTI_CUT_DWELL_GRID = {
    "schumann-op48-5": [[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]],
    "chopin-op28-4": [[0.5, 1.0, 1.5], [0.5, 1.0, 1.5], [0.5, 1.0, 1.5]],
}
ARMS = ("flat_fixed_publisher", "flat_uniform_uncertain", "flat_metric_uncertain", "geom_uniform_uncertain")


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        HERE / "learned-weights-protocol.json",
        Path(__file__).resolve(),
        HERE / "multi_cut_dwell.py",
        HERE / "models/multi_cut_dwell.gnn.md",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/multi-cut-protocol-v1",
        "parent_protocol": {
            "path": "coupled_midi/flat-prior-protocol.json",
            "sha256": sha(HERE / "flat-prior-protocol.json"),
        },
        "seeds": list(seeds),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in _freeze_paths()},
    }
    save_json(path, payload)
    return payload


def check_freeze(path, seeds):
    data = json.loads(Path(path).read_bytes())
    if list(data["seeds"]) != list(seeds):
        raise ValueError("Frozen seeds changed")
    if sha(HERE / "flat-prior-protocol.json") != data["parent_protocol"]["sha256"]:
        raise ValueError("Parent flat-prior protocol changed")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _multi_cut_items(spec_seeds):
    base_specs = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base_specs, spec_seeds)
    items = []
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if len(ref_cuts) < 3:
            continue
        wid = work["id"]
        if wid not in MULTI_CUT_DWELL_GRID:
            raise ValueError(f"No declared multi-cut dwell grid for {wid}")
        if len(MULTI_CUT_DWELL_GRID[wid]) != len(ref_cuts) - 1:
            raise ValueError(f"Multi-cut grid stage count disagrees for {wid}")
        items.append((cohort, work, score, ref_cuts, cue, cases, steps))
    return items


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag, midi_only):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)
    spec = load_multi_cut_model()
    items = _multi_cut_items(seeds)

    if preflight:
        payload = {"freeze": freeze, "works": {}}
        for cohort, work, score, ref_cuts, cue, cases, steps in items:
            wid = work["id"]
            rows = []
            for seed, case in cases:
                grid = MULTI_CUT_DWELL_GRID[wid]
                stage = prepare_multi_cut_dwell_stage(
                    case, cue, spec, grid, excerpt_start_tick=work["excerpt"][0],
                    onset_prior_mode="flat", dwell_prior_mode="uniform", mode_name="preflight",
                )
                rows.append({
                    "seed": seed,
                    "eight_bar_support_ticks": [case.pulse.tick(t) for t in stage.supported_starts],
                    "gap_ticks": [case.pulse.tick(stage.gap[0]), case.pulse.tick(stage.gap[1])],
                    "state_count": len(stage.packet["prior"]),
                    "n_pulses": case.pulse.size,
                    "reference_cuts": ref_cuts,
                    "stage_candidate_dwells_pulses": stage.stage_candidate_dwells_pulses,
                })
            payload["works"][wid] = rows
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", payload)
        print(f"Preflight OK for {len(items)} multi-cut works.")
        return

    jobs, job_meta = [], []
    for cohort, work, score, ref_cuts, cue, cases, steps in items:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        true_dwells = [float(x) for x in cue.dwell_quarters]
        for seed, case in cases:
            arm_configs = {
                "flat_fixed_publisher": (
                    [[dq] for dq in true_dwells], "flat", "uniform",
                ),
                "flat_uniform_uncertain": (MULTI_CUT_DWELL_GRID[wid], "flat", "uniform"),
                "flat_metric_uncertain": (MULTI_CUT_DWELL_GRID[wid], "flat", "metric"),
                "geom_uniform_uncertain": (MULTI_CUT_DWELL_GRID[wid], "geometric", "uniform"),
            }
            for arm in ARMS:
                dwell_lists, onset_mode, dwell_mode = arm_configs[arm]
                stage = prepare_multi_cut_dwell_stage(
                    case, cue, spec, dwell_lists, excerpt_start_tick=ex0,
                    onset_prior_mode=onset_mode, dwell_prior_mode=dwell_mode, mode_name=arm,
                )
                idx = len(jobs)
                jobs.append(stage.packet)
                job_meta.append((idx, arm, wid, cohort, seed, stage, ref_cuts))
    print(f"Dispatching {len(jobs)} native RxInfer multi-cut chains...", flush=True)
    raw = infer_semi_markov_batch(jobs)
    posteriors = [row["posterior"] for row in raw["results"]]
    rows = []
    max_fb_err = 0.0
    for idx, arm, wid, cohort, seed, stage, ref_cuts in job_meta:
        summary = summarize_multi_cut_dwell(stage, posteriors[idx], ref_cuts)
        max_fb_err = max(max_fb_err, summary["native_max_error"])
        rows.append({
            "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
            "reference_cuts": list(ref_cuts),
            **summary,
        })
    # True published dwells per work from cue are added from items metadata
    true_dwells_by_work = {work["id"]: [float(x) for x in cue.dwell_quarters] for _, work, _, _, cue, _, _ in items}
    for row in rows:
        row["true_dwell_quarters"] = true_dwells_by_work[row["work"]]

    summary = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        by_work = {}
        for wid in sorted({r["work"] for r in arm_rows}):
            wr = [r for r in arm_rows if r["work"] == wid]
            by_work[wid] = {
                "masks": len(wr),
                "exact": sum(bool(r["exact"]) for r in wr),
                "mean_abs_cut_error_quarters": [
                    mean(abs(e) for r in wr for e in [r["cut_errors_quarters"][i]]) for i in range(len(wr[0]["cut_errors_quarters"]))
                ],
                "mean_prob_on_true_cuts": mean(r["mean_prob_on_true_cuts"] for r in wr),
                "mean_stage_dwell_entropies_bits": [
                    mean(r["stage_dwell_entropies_bits"][i] for r in wr)
                    for i in range(len(wr[0]["stage_dwell_entropies_bits"]))
                ],
                "mean_stage_map_dwell_quarters": [
                    mean(r["stage_map_dwell_quarters"][i] for r in wr)
                    for i in range(len(wr[0]["stage_map_dwell_quarters"]))
                ],
            }
        summary[arm] = by_work

    report = {
        "schema": "gnn-domain-music/multi-cut-dwell-benchmark-v1",
        "native_runtime": raw["runtime"],
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb_err,
        "model": {k: v for k, v in spec.items() if k != "sha256"} | {"sha256": spec["sha256"]},
        "dwell_grid": MULTI_CUT_DWELL_GRID,
        "true_dwells_by_work": true_dwells_by_work,
        "summary": summary,
        "rows": rows,
        "protocol": {
            "primary": "flat onset prior with per-stage uniform uncertain dwell over declared grid",
            "baselines": "flat fixed published dwells (oracle duration control) and geometric uncertain dwell",
            "cuts": "onset and every interior stage-entry plus final exit decoded by posterior median of their exact cut distributions",
            "states": "state count linear in sum over stages of sum over candidate dwells of 2*d; no Cartesian product",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb_err,
        "summary": summary,
    })
    print(f"Done: {len(jobs)} native RxInfer multi-cut chains; max FB error={max_fb_err:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--write-freeze", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--midi-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.freeze, args.development, args.preflight, args.write_freeze, args.midi_only)


if __name__ == "__main__":
    main()
