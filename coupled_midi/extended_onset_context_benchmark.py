"""Native benchmark for extended onset context features and long-dwell tie-breaking."""

import argparse
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE
from coupled_midi.extended_exit_cues import FEATURE_NAMES, extended_pair_probs
from coupled_midi.extended_onset_context import (
    CANDIDATE_FEATURES, build_extended_onset_sample, evaluate_onset_sample,
    fit_joint_weights, load_extended_onset_model, nested_sparse_feature_fit,
    prepare_extended_flat_onset_stage, prepare_long_dwell_context_stage,
)
from coupled_midi.flat_prior import load_flat_onset_model, prepare_flat_contextual_stage, summarize_flat_result
from coupled_midi.flat_prior_benchmark import _load_study_items, infer_semi_markov_batch
from coupled_midi.long_dwell import load_long_dwell_model, prepare_long_dwell_stage, summarize_long_dwell
from coupled_midi.long_dwell_benchmark import _load_items as load_long_dwell_items
from coupled_midi.flat_prior_benchmark import _apply_cuts_to_score
from coupled_midi.tempo_gate import HERE
from real_midi.engine import load_models
from real_midi.score import write_score
from real_midi.study import parse_seeds, save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "extended-onset-context-protocol.json"
PRIOR_ARMS = ("flat_8b", "old4_nonneg_loo", "nested_sparse_single_loo", "all10_nonneg_loo")
LONG_ARMS = ("flat_base", "context_nested_sparse_external")


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        HERE / "learned-weights-protocol.json",
        HERE / "long-dwell-protocol.json",
        HERE / "extended-exit-cues-protocol.json",
        Path(__file__).resolve(),
        HERE / "extended_onset_context.py",
        HERE / "extended_exit_cues.py",
        HERE / "models/extended_onset_context.gnn.md",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/extended-onset-context-protocol-v1",
        "parent_protocols": [
            {"path": rel, "sha256": sha(HERE / rel)}
            for rel in ("learned-weights-protocol.json", "long-dwell-protocol.json", "extended-exit-cues-protocol.json")
        ],
        "seeds": list(seeds),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in _freeze_paths()},
    }
    save_json(path, payload)
    return payload


def check_freeze(path, seeds):
    data = json.loads(Path(path).read_bytes())
    if list(data["seeds"]) != list(seeds):
        raise ValueError("Frozen seeds changed")
    for parent in data["parent_protocols"]:
        if sha(HERE / parent["path"]) != parent["sha256"]:
            raise ValueError(f"Parent protocol changed: {parent['path']}")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _load_prior_datasets(spec, flat_spec, seeds):
    base = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base, seeds)
    data, meta = {}, {}
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        wid = work["id"]
        meta[wid] = {
            "cohort": cohort, "excerpt": list(work["excerpt"]),
            "reference_cuts": list(ref_cuts), "rates_bpm": [float(x) for x in cue.rates_bpm],
            "dwell_quarters": [float(x) for x in cue.dwell_quarters],
        }
        data[wid] = [
            build_extended_onset_sample(
                case, cue, flat_spec, ref_cuts, work_id=wid, cohort=cohort,
                seed=seed, excerpt_start_tick=work["excerpt"][0],
            )
            for seed, case in cases
        ]
    info = {
        "items": {wid: {"work": None, "cases": []} for wid in data},
        "cases": {},
    }
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        info["items"][work["id"]]["work"] = work
        info["items"][work["id"]]["cases"] = cases
        info["items"][work["id"]].update({
            "score": score, "ref_cuts": ref_cuts, "cue": cue, "steps": steps,
        })
    return data, meta, info


def _run_nested_folds(data, fresh_info, l2, cap, nonnegative=True):
    folds = {}
    for held in fresh_info:
        training = {wid: [s for s in data[wid] if not s["trivial"]] for wid in fresh_info if wid != held}
        folds[held] = nested_sparse_feature_fit(
            training, l2=l2, max_log_odds=cap, nonnegative=nonnegative,
        )
    external_training = {wid: [s for s in data[wid] if not s["trivial"]] for wid in fresh_info}
    external = nested_sparse_feature_fit(
        external_training, l2=l2, max_log_odds=cap, nonnegative=nonnegative,
    )
    return folds, external


def _run_joint_folds(data, fresh_info, feature_count, l2, cap, nonnegative=True):
    folds = {}
    for held in fresh_info:
        training = [
            s for wid in fresh_info if wid != held for s in data[wid] if not s["trivial"]
        ]
        folds[held] = fit_joint_weights(
            training, feature_count, l2=l2, max_log_odds=cap, nonnegative=nonnegative,
        )
    external_training = [s for wid in fresh_info for s in data[wid] if not s["trivial"]]
    external = fit_joint_weights(
        external_training, feature_count, l2=l2, max_log_odds=cap, nonnegative=nonnegative,
    )
    return folds, external


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)
    spec = load_extended_onset_model()
    flat_spec = load_flat_onset_model()
    long_spec = load_long_dwell_model()
    l2 = float(spec["l2_penalty"])
    cap = float(spec["max_log_odds"])

    data, meta, info = _load_prior_datasets(spec, flat_spec, seeds)
    fresh_info = sorted(
        wid for wid, meta_row in meta.items()
        if meta_row["cohort"] == "fresh" and any(not s["trivial"] for s in data[wid])
    )
    old4_folds, old4_external = _run_joint_folds(data, fresh_info, 4, l2, cap, True)
    nested_folds, nested_external = _run_nested_folds(data, fresh_info, l2, cap, True)
    all10_folds, all10_external = _run_joint_folds(data, fresh_info, 10, l2, cap, True)
    prior_folds = {
        "old4_nonneg_loo": (old4_folds, old4_external),
        "nested_sparse_single_loo": (nested_folds, nested_external),
        "all10_nonneg_loo": (all10_folds, all10_external),
    }
    long_provenance, long_items = load_long_dwell_items(seeds)

    if preflight:
        payload = {
            "freeze": freeze,
            "prior_works": {wid: {"cohort": meta[wid]["cohort"], "masks": len(data[wid])} for wid in sorted(data)},
            "fresh_informative_works": fresh_info,
            "nested_folds": {
                wid: {"selected_feature": fit["selected_feature"], "weight": fit["weight_value"],
                      "inner_candidates": fit["inner_candidates"]}
                for wid, fit in nested_folds.items()
            },
            "nested_external": {
                "selected_feature": nested_external["selected_feature"],
                "weight": nested_external["weight_value"],
            },
            "long_dwell_works": [work["id"] for work, *_ in long_items],
            "candidate_features": list(CANDIDATE_FEATURES),
        }
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", payload)
        print(json.dumps(payload, indent=2))
        return

    # ---------- Prior onset native chains ----------
    jobs, job_meta = [], []
    for wid in sorted(data):
        work = info["items"][wid]["work"]
        ref_cuts = info["items"][wid]["ref_cuts"]
        cue = info["items"][wid]["cue"]
        ex0 = work["excerpt"][0]
        for seed, case in info["items"][wid]["cases"]:
            sample = next(s for s in data[wid] if s["seed"] == seed)
            for arm in PRIOR_ARMS:
                if arm == "flat_8b":
                    stage = prepare_flat_contextual_stage(
                        case, cue, flat_spec, excerpt_start_tick=ex0, use_contextual=False,
                    )
                    weights, fit_kind = None, None
                else:
                    fold_dict, external = prior_folds[arm]
                    if wid in fold_dict:
                        fit = fold_dict[wid]
                        fit_kind = "held_out"
                    elif meta[wid]["cohort"] == "historical_extended_comparator":
                        fit = external
                        fit_kind = "all_fresh_external"
                    else:
                        fit = external
                        fit_kind = "all_fresh_trivial_support"
                    weights = fit["weights"]
                    stage = prepare_extended_flat_onset_stage(
                        case, cue, flat_spec, weights, excerpt_start_tick=ex0,
                    )
                job_meta.append((len(jobs), arm, wid, meta[wid]["cohort"], seed, stage, ref_cuts,
                                 fit_kind, weights, sample))
                jobs.append(stage.packet)
    print(f"Dispatching {len(jobs)} native RxInfer extended-onset chains...", flush=True)
    raw_prior = infer_semi_markov_batch(jobs)
    posteriors = [row["posterior"] for row in raw_prior["results"]]
    prior_rows = []
    max_fb = 0.0
    max_closed_native = 0.0
    for idx, arm, wid, cohort, seed, stage, ref_cuts, fit_kind, weights, sample in job_meta:
        summary = summarize_flat_result(stage, posteriors[idx], ref_cuts)
        max_fb = max(max_fb, summary["native_max_error"])
        row = {
            "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
            "exact": summary["exact"],
            "cut_ticks": summary["cut_ticks"],
            "cut_errors_quarters": summary["cut_errors_quarters"],
            "p_true": summary["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
            "entropy_bits": summary["entropy_bits"],
            "native_max_error": summary["native_max_error"],
            "fit_kind": fit_kind,
            "support_ticks": sample["support_ticks"],
        }
        if fit_kind:
            probs = extended_pair_probs(sample, weights, cap)
            closed_p = probs[sample["target_index"]]
            err = abs(closed_p - row["p_true"])
            # For trivial single-support works native mode mass is 1.0 by normalization
            if sample["trivial"]:
                err = abs(1.0 - row["p_true"])
            max_closed_native = max(max_closed_native, err)
            row["conditional_logit_p_true"] = closed_p
            row["conditional_logit_vs_native_error"] = err
            row["weights"] = weights
        prior_rows.append(row)

    # ---------- Long-dwell native chains ----------
    long_jobs, long_meta = [], []
    for work, score, targets, cue, cases in long_items:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        for seed, case, plan in cases:
            for arm in LONG_ARMS:
                if arm == "flat_base":
                    stage = prepare_long_dwell_stage(
                        case, cue, long_spec, excerpt_start_tick=ex0, onset_prior_mode="flat",
                    )
                else:
                    stage = prepare_long_dwell_context_stage(
                        case, cue, long_spec, nested_external["weights"],
                        excerpt_start_tick=ex0, onset_prior_mode="flat",
                        max_log_odds=cap,
                    )
                long_meta.append((len(long_jobs), arm, wid, seed, stage, list(targets["tempo"]), case, score))
                long_jobs.append(stage.packet)
    print(f"Dispatching {len(long_jobs)} native RxInfer long-dwell context chains...", flush=True)
    raw_long = infer_semi_markov_batch(long_jobs)
    long_posteriors = [row["posterior"] for row in raw_long["results"]]
    long_rows = []
    for idx, arm, wid, seed, stage, ref_cuts, case, score in long_meta:
        summary = summarize_long_dwell(stage, long_posteriors[idx], ref_cuts)
        max_fb = max(max_fb, summary["native_max_error"])
        row = {
            "work": wid, "seed": seed, "arm": arm,
            "exact": summary["exact"],
            "cut_ticks": summary["cut_ticks"],
            "reference_cuts": ref_cuts,
            "cut_errors_quarters": summary["cut_errors_quarters"],
            "prob_true_onset": summary["prob_true_onset"],
            "prob_by_onset_tick": summary["prob_by_onset_tick"],
            "entropy_bits": summary["entropy_bits"],
            "state_count": summary["state_count"],
            "expanded_state_count": summary["expanded_state_count"],
            "compression_ratio": summary["compression_ratio"],
            "native_max_error": summary["native_max_error"],
            "dwell_pulses": list(stage.dwell_pulses),
            "weights": nested_external["weights"] if arm != "flat_base" else None,
        }
        long_rows.append(row)

    prior_summary = {}
    for arm in PRIOR_ARMS:
        arm_rows = [r for r in prior_rows if r["arm"] == arm]
        by_work = {}
        for wid in sorted({r["work"] for r in arm_rows}):
            wr = [r for r in arm_rows if r["work"] == wid]
            by_work[wid] = {
                "cohort": wr[0]["cohort"], "masks": len(wr),
                "exact": sum(bool(r["exact"]) for r in wr),
                "mean_p_true": mean(r["p_true"] for r in wr),
                "mean_abs_cut_error_quarters": mean(abs(e) for r in wr for e in r["cut_errors_quarters"]),
            }
        prior_summary[arm] = by_work
    long_summary = {}
    for arm in LONG_ARMS:
        arm_rows = [r for r in long_rows if r["arm"] == arm]
        long_summary[arm] = {}
        for wid in sorted({r["work"] for r in arm_rows}):
            wr = [r for r in arm_rows if r["work"] == wid]
            long_summary[arm][wid] = {
                "masks": len(wr),
                "exact": sum(bool(r["exact"]) for r in wr),
                "mean_prob_true_onset": mean(r["prob_true_onset"] for r in wr),
                "mean_abs_cut_error_quarters": mean(abs(e) for r in wr for e in r["cut_errors_quarters"]),
                "state_count": wr[0]["state_count"],
                "compression_ratio": wr[0]["compression_ratio"],
            }

    def _write_fold_report(folds, external):
        def _fit_out(fit):
            return {
                "selected_feature": fit.get("selected_feature"),
                "weight_value": fit.get("weight_value"),
                "weights": fit["weights"],
                "inner_candidates": fit.get("inner_candidates"),
                "training_masks": fit["training_masks"],
                "objective": fit["objective"], "converged": fit["converged"],
            }
        return {
            "folds": {wid: _fit_out(fit) for wid, fit in folds.items()},
            "external_all_fresh": _fit_out(external),
        }

    report = {
        "schema": "gnn-domain-music/extended-onset-context-benchmark-v1",
        "native_runtime": raw_prior["runtime"],
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(jobs) + len(long_jobs),
        "native_chain_counts": {"prior_onset": len(jobs), "long_dwell": len(long_jobs)},
        "max_inhomogeneous_fb_error": max_fb,
        "max_conditional_logit_vs_native_error": max_closed_native,
        "model": {k: v for k, v in spec.items() if k != "sha256"} | {"sha256": spec["sha256"]},
        "feature_names": list(FEATURE_NAMES),
        "candidate_features": list(CANDIDATE_FEATURES),
        "fresh_informative_works": fresh_info,
        "work_meta": meta,
        "folds": {
            arm: _write_fold_report(*prior_folds[arm]) for arm in prior_folds
        },
        "prior_summary": prior_summary,
        "prior_rows": prior_rows,
        "long_dwell_works": [work["id"] for work, *_ in long_items],
        "long_dwell_summary": long_summary,
        "long_dwell_rows": long_rows,
        "protocol": {
            "primary": "nested_sparse_single_loo: inside each fresh training fold, select one feature from the six prospective features by inner leave-one-work-out exact then mean p(true), fit nonnegative L2=1.0 conditional logit on that feature only, evaluate held-out work; historical extended comparators and long-dwell works evaluated externally with fresh-trained weights",
            "secondary": "old4_nonneg_loo reproduces the original four-family negative; all10_nonneg_loo fits all ten features jointly as a negative/high-variance ablation",
            "long_dwell": "external chosen feature/weight applied to Grieg and Naujalis compressed long-dwell stages without using their labels",
            "features": list(FEATURE_NAMES),
            "historical_separation": "no historical comparator or long-dwell work enters any fold training or feature selection",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_chains": report["total_native_chains"],
        "max_inhomogeneous_fb_error": max_fb,
        "max_conditional_logit_vs_native_error": max_closed_native,
        "prior_summary": prior_summary,
        "long_dwell_summary": long_summary,
        "nested_external": report["folds"]["nested_sparse_single_loo"]["external_all_fresh"],
    })
    save_json(output / "onset-context-weights.json", {
        "schema": "gnn-domain-music/extended-onset-context-weights-v1",
        "seeds": list(seeds),
        "folds": report["folds"],
        "feature_names": list(FEATURE_NAMES),
    })
    # Export MIDI only for context arm seed 11 (deterministic, fast)
    for work, score, targets, cue, cases in long_items:
        wid = work["id"]
        seed, case, plan = cases[0]
        row = next(r for r in long_rows if r["work"] == wid and r["seed"] == seed and r["arm"] == "context_nested_sparse_external")
        stage = next(st for idx, arm, w, s, st, *_ in long_meta if w == wid and s == seed and arm == "context_nested_sparse_external")
        recovered = _apply_cuts_to_score(score, case, stage.gap, stage.rates, row["cut_ticks"])
        folder = output / wid
        folder.mkdir(parents=True, exist_ok=True)
        write_score(folder / "recovered_context.mid", recovered)
        save_json(folder / "context_row_seed11.json", row)
    print(f"Done: {report['total_native_chains']} native chains; max FB={max_fb:.3e}; "
          f"max closed/native={max_closed_native:.3e}; nested external feature="
          f"{nested_external['selected_feature']} weight={nested_external['weight_value']:.4f}")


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
