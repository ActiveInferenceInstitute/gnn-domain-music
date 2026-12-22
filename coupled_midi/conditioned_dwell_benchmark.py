"""Benchmark onset-conditioned sparse multi-cut dwell against the old path prior."""

import argparse
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE
from coupled_midi.conditioned_dwell import (
    load_conditioned_dwell_model, prepare_conditioned_dwell_stage,
    summarize_conditioned_dwell, summarize_path_posterior,
)
from coupled_midi.flat_prior_benchmark import _load_study_items, infer_semi_markov_batch
from coupled_midi.multi_cut_dwell import prepare_multi_cut_dwell_stage, summarize_multi_cut_dwell
from coupled_midi.multi_cut_dwell_benchmark import MULTI_CUT_DWELL_GRID
from coupled_midi.tempo_gate import HERE
from real_midi.engine import load_models
from real_midi.study import parse_seeds, save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "conditioned-dwell-protocol.json"
NEW_ARMS = ("conditioned_flat_uniform", "conditioned_flat_metric", "conditioned_geom_uniform")
OLD_ARMS = ("old_path_prior_uniform", "old_path_prior_metric", "flat_fixed_publisher")
ARMS = NEW_ARMS + OLD_ARMS


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        HERE / "multi-cut-protocol.json",
        Path(__file__).resolve(),
        HERE / "conditioned_dwell.py",
        HERE / "multi_cut_dwell.py",
        HERE / "models/conditioned_sparse_dwell.gnn.md",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/conditioned-dwell-protocol-v1",
        "parent_protocol": {
            "path": "coupled_midi/multi-cut-protocol.json",
            "sha256": sha(HERE / "multi-cut-protocol.json"),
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
    if sha(HERE / "multi-cut-protocol.json") != data["parent_protocol"]["sha256"]:
        raise ValueError("Parent multi-cut protocol changed")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _items(seeds):
    base_specs = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base_specs, seeds)
    selected = []
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if len(ref_cuts) < 3:
            continue
        wid = work["id"]
        if wid not in MULTI_CUT_DWELL_GRID:
            raise ValueError(f"Missing declared grid for {wid}")
        selected.append((cohort, work, score, ref_cuts, cue, cases, steps))
    return selected


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)
    spec = load_conditioned_dwell_model()
    items = _items(seeds)

    if preflight:
        payload = {"freeze": freeze, "works": {}}
        for cohort, work, score, ref_cuts, cue, cases, steps in items:
            wid = work["id"]
            rows = []
            for seed, case in cases:
                st = prepare_conditioned_dwell_stage(
                    case, cue, spec, MULTI_CUT_DWELL_GRID[wid],
                    excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
                    dwell_prior_mode="uniform", mode_name="preflight",
                )
                rows.append({
                    "seed": seed,
                    "support_ticks": [case.pulse.tick(t) for t in st.supported_starts],
                    "state_count": st.state_count,
                    "n_pulses": case.pulse.size,
                    "feasible_paths_by_onset": {
                        str(case.pulse.tick(t0)): len(st.onset_paths[t0]) for t0 in st.supported_starts
                    },
                    "reference_cuts": list(ref_cuts),
                })
            payload["works"][wid] = rows
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", payload)
        print(f"Preflight OK for {len(items)} works: " + ", ".join(
            f"{wid}={payload['works'][wid][0]['state_count']} states" for wid in payload["works"]))
        return

    jobs, job_meta = [], []
    for cohort, work, score, ref_cuts, cue, cases, steps in items:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        grid = MULTI_CUT_DWELL_GRID[wid]
        true_dwells = [float(x) for x in cue.dwell_quarters]
        for seed, case in cases:
            for arm in ARMS:
                if arm in NEW_ARMS:
                    onset_mode = "geometric" if arm == "conditioned_geom_uniform" else "flat"
                    dwell_mode = "metric" if arm == "conditioned_flat_metric" else "uniform"
                    stage = prepare_conditioned_dwell_stage(
                        case, cue, spec, grid, excerpt_start_tick=ex0,
                        onset_prior_mode=onset_mode, dwell_prior_mode=dwell_mode, mode_name=arm,
                    )
                else:
                    if arm == "flat_fixed_publisher":
                        dwell_lists, onset_mode, dwell_mode = [[dq] for dq in true_dwells], "flat", "uniform"
                    elif arm == "old_path_prior_uniform":
                        dwell_lists, onset_mode, dwell_mode = grid, "flat", "uniform"
                    else:
                        dwell_lists, onset_mode, dwell_mode = grid, "flat", "metric"
                    stage = prepare_multi_cut_dwell_stage(
                        case, cue, spec, dwell_lists, excerpt_start_tick=ex0,
                        onset_prior_mode=onset_mode, dwell_prior_mode=dwell_mode, mode_name=arm,
                    )
                job_meta.append((len(jobs), arm, wid, cohort, seed, stage, ref_cuts, case, true_dwells))
                jobs.append(stage.packet)
    print(f"Dispatching {len(jobs)} native RxInfer conditioned/old multi-cut chains...", flush=True)
    raw = infer_semi_markov_batch(jobs)
    posteriors = [row["posterior"] for row in raw["results"]]
    rows = []
    max_fb = 0.0
    max_path_native_onset_error = 0.0
    for idx, arm, wid, cohort, seed, stage, ref_cuts, case, true_dwells in job_meta:
        posterior = posteriors[idx]
        if arm in NEW_ARMS:
            median_summary = summarize_conditioned_dwell(stage, posterior, ref_cuts)
            path_summary = summarize_path_posterior(
                stage, ref_cuts, advance_probability=spec["advance_probability"]
            )
            max_fb = max(max_fb, median_summary["native_max_error"])
            err = max(
                abs(median_summary["onset_posterior_by_tick"][k] - path_summary["onset_posterior_by_tick"][k])
                for k in median_summary["onset_posterior_by_tick"]
            )
            max_path_native_onset_error = max(max_path_native_onset_error, err)
            row = {
                "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
                "decode_family": "conditioned_sparse",
                "true_dwell_quarters": true_dwells,
                "reference_cuts": list(ref_cuts),
                "state_count": stage.state_count,
                "n_pulses": case.pulse.size,
                "native_max_error": median_summary["native_max_error"],
                "median_exact": median_summary["exact"],
                "median_cut_ticks": median_summary["cut_ticks"],
                "median_cut_errors_quarters": median_summary["cut_errors_quarters"],
                "prob_true_onset": median_summary["prob_true_onset"],
                "onset_posterior_by_tick": median_summary["onset_posterior_by_tick"],
                "stage_map_dwell_quarters": median_summary["stage_map_dwell_quarters"],
                "stage_dwell_posteriors": median_summary["stage_dwell_posteriors"],
                "stage_dwell_entropies_bits": median_summary["stage_dwell_entropies_bits"],
                "true_stage_branch_posteriors": median_summary["true_stage_branch_posteriors"],
                "prob_on_true_cuts": median_summary["prob_on_true_cuts"],
                "mean_prob_on_true_cuts": median_summary["mean_prob_on_true_cuts"],
                "path_map_exact": path_summary["path_map_exact"],
                "path_map_onset_exact": path_summary["path_map_onset_exact"],
                "path_map": path_summary["path_map"],
                "path_count": path_summary["path_count"],
                "prob_true_onset_path": path_summary["prob_true_onset_path"],
                "prob_on_true_cuts_path": path_summary["prob_on_true_cuts_path"],
                "true_stage_branch_posteriors_path": path_summary["true_stage_branch_posteriors_path"],
                "path_vs_native_onset_error": err,
            }
        else:
            summary = summarize_multi_cut_dwell(stage, posterior, ref_cuts)
            max_fb = max(max_fb, summary["native_max_error"])
            row = {
                "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
                "decode_family": "old_shared_prefix",
                "true_dwell_quarters": true_dwells,
                "reference_cuts": list(ref_cuts),
                "state_count": stage_state_count(stage),
                "n_pulses": case.pulse.size,
                "native_max_error": summary["native_max_error"],
                "median_exact": summary["exact"],
                "median_cut_ticks": summary["cut_ticks"],
                "median_cut_errors_quarters": summary["cut_errors_quarters"],
                "prob_true_onset": summary["prob_on_true_cuts"][0],
                "stage_map_dwell_quarters": summary["stage_map_dwell_quarters"],
                "stage_dwell_posteriors": summary["stage_dwell_posteriors"],
                "stage_dwell_entropies_bits": summary["stage_dwell_entropies_bits"],
                "true_stage_branch_posteriors": summary["true_stage_branch_posteriors"],
                "prob_on_true_cuts": summary["prob_on_true_cuts"],
                "mean_prob_on_true_cuts": summary["mean_prob_on_true_cuts"],
                "path_map_exact": None,
                "path_map_onset_exact": None,
                "path_map": None,
                "path_count": None,
                "prob_true_onset_path": None,
                "prob_on_true_cuts_path": None,
                "true_stage_branch_posteriors_path": None,
                "path_vs_native_onset_error": None,
            }
        rows.append(row)

    def _summary():
        out = {}
        for arm in ARMS:
            arm_rows = [r for r in rows if r["arm"] == arm]
            by_work = {}
            for wid in sorted({r["work"] for r in arm_rows}):
                wr = [r for r in arm_rows if r["work"] == wid]
                entry = {
                    "masks": len(wr),
                    "median_exact": sum(bool(r["median_exact"]) for r in wr),
                    "mean_abs_cut_error_quarters": mean(
                        abs(e) for r in wr for e in r["median_cut_errors_quarters"]
                    ),
                    "mean_prob_true_onset": mean(r["prob_true_onset"] for r in wr),
                    "mean_mean_prob_on_true_cuts": mean(r["mean_prob_on_true_cuts"] for r in wr),
                    "state_count": [r["state_count"] for r in wr],
                    "n_pulses": wr[0]["n_pulses"],
                }
                if wr[0]["path_map_exact"] is not None:
                    entry.update({
                        "path_map_exact": sum(bool(r["path_map_exact"]) for r in wr),
                        "path_map_onset_exact": sum(bool(r["path_map_onset_exact"]) for r in wr),
                        "mean_path_map_probability": mean(r["path_map"]["posterior_probability"] for r in wr),
                        "mean_prob_true_onset_path": mean(r["prob_true_onset_path"] for r in wr),
                        "mean_path_true_cuts": mean(
                            sum(r["prob_on_true_cuts_path"]) / len(r["prob_on_true_cuts_path"]) for r in wr
                        ),
                    })
                by_work[wid] = entry
            out[arm] = by_work
        return out

    summary = _summary()
    report = {
        "schema": "gnn-domain-music/conditioned-dwell-benchmark-v1",
        "native_runtime": raw["runtime"],
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb,
        "max_path_posterior_vs_native_onset_error": max_path_native_onset_error,
        "model": {k: v for k, v in spec.items() if k != "sha256"} | {"sha256": spec["sha256"]},
        "dwell_grid": MULTI_CUT_DWELL_GRID,
        "summary": summary,
        "rows": rows,
        "protocol": {
            "research_hypothesis": "Conditioning the per-stage dwell branch prior on bracket feasibility for each onset and keeping onset prior uniform 1/|S| removes the late-onset dilution negative observed in the shared-prefix multi-cut study.",
            "new_arms": "conditioned_flat_uniform (primary), conditioned_flat_metric, conditioned_geom_uniform (survival-bias negative control)",
            "old_arms": "old_path_prior_uniform/metric (exact shared-prefix multi-cut baseline) and flat_fixed_publisher (oracle duration control)",
            "decoders": "median_cuts decodes each cut marginal median (same as multi-cut study); path_map is the exact joint MAP over complete feasible (onset, branch-path) hypotheses",
            "path_posterior_check": "path posterior onset marginals are compared to native RxInfer onset marginals for every conditioned chain",
            "states": "sparse run-length states keyed by (onset, stage, cumulative offset, branch); chopin 45-59 states, schumann 33-35 states",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb,
        "max_path_posterior_vs_native_onset_error": max_path_native_onset_error,
        "summary": summary,
    })
    for row in rows:
        if row["seed"] == seeds[0]:
            folder = output / row["work"]
            folder.mkdir(parents=True, exist_ok=True)
            save_json(folder / f"{row['arm']}-seed{row['seed']}.json", row)
    print(f"Done: {len(jobs)} native chains; max FB error={max_fb:.3e}; "
          f"max path-vs-native onset error={max_path_native_onset_error:.3e}")


def stage_state_count(stage):
    return len(stage.packet["prior"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--write-freeze", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.freeze, args.development, args.preflight, args.write_freeze)


if __name__ == "__main__":
    main()
