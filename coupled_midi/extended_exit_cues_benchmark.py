"""Native benchmark of extended multi-scale exit cues on calibrated dwell."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE
from coupled_midi.calibrated_dwell import load_calibrated_dwell_model, summarize_calibrated_dwell
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.extended_exit_cues import (
    FEATURE_NAMES, NEW_EXIT_FEATURES, build_extended_exit_sample,
    extended_pair_probs, fit_generic_conditional_logit, load_extended_exit_model,
    prepare_extended_calibrated_dwell_stage,
)
from coupled_midi.flat_prior_benchmark import DWELL_SETS, _load_study_items, infer_semi_markov_batch
from coupled_midi.tempo_gate import HERE
from real_midi.engine import load_models
from real_midi.study import parse_seeds, save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "extended-exit-cues-protocol.json"
ARMS = (
    "flat_attack", "flat_metric", "old4_nonneg_loo",
    "extended10_nonneg_loo", "extended10_signed_loo", "extended10_nonneg_metric_loo",
)


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        HERE / "learned-weights-protocol.json",
        Path(__file__).resolve(),
        HERE / "extended_exit_cues.py",
        HERE / "models/extended_exit_cues.gnn.md",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/extended-exit-cues-protocol-v1",
        "parent_protocol": {
            "path": "coupled_midi/learned-weights-protocol.json",
            "sha256": sha(HERE / "learned-weights-protocol.json"),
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
    if sha(HERE / "learned-weights-protocol.json") != data["parent_protocol"]["sha256"]:
        raise ValueError("Parent learned-weights protocol changed")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _load_datasets(ext_spec, seeds):
    base_specs = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base_specs, seeds)
    uniform, metric, items = {}, {}, {}
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        wid = work["id"]
        if wid not in DWELL_SETS:
            continue
        ex0 = work["excerpt"][0]
        uniform[wid] = [
            build_extended_exit_sample(
                case, cue, ext_spec, DWELL_SETS[wid], ref_cuts, work_id=wid,
                cohort=cohort, seed=seed, excerpt_start_tick=ex0, dwell_prior_mode="uniform",
            )
            for seed, case in cases
        ]
        metric[wid] = [
            build_extended_exit_sample(
                case, cue, ext_spec, DWELL_SETS[wid], ref_cuts, work_id=wid,
                cohort=cohort, seed=seed, excerpt_start_tick=ex0, dwell_prior_mode="metric",
            )
            for seed, case in cases
        ]
        items[wid] = {
            "work": work, "score": score, "ref_cuts": ref_cuts, "cue": cue,
            "cases": cases, "steps": steps,
        }
    return items, uniform, metric


def _slice_sample(sample, count):
    return {
        **sample,
        "feature_names": sample["feature_names"][:count],
        "pairs": [pair | {"features": pair["features"][:count]} for pair in sample["pairs"]],
    }


def _fit_folds(datasets, feature_count, l2, max_log_odds, nonnegative):
    works = sorted(datasets)
    folds = {}
    for held in works:
        training = [
            _slice_sample(sample, feature_count)
            for wid in works if wid != held for sample in datasets[wid]
        ]
        fit = fit_generic_conditional_logit(
            training, l2=l2, nonnegative=nonnegative, max_log_odds=max_log_odds,
        )
        folds[held] = {
            "weights": {k: v for k, v in fit["weights"].items() if k in FEATURE_NAMES[:feature_count]},
            "l2": fit["l2"], "nonnegative": fit["nonnegative"],
            "training_masks": fit["training_masks"], "objective": fit["objective"],
            "iterations": fit["iterations"], "converged": fit["converged"],
        }
    return folds


def _tick_to_frame(case, tick):
    for t in range(case.pulse.size):
        if case.pulse.tick(t) == tick:
            return t
    raise ValueError(f"Tick {tick} not on pulse grid")


def _pair_metrics(stage, posterior, reference_cuts):
    pulse = stage.case.pulse
    steps = pulse.steps
    true_onset_frame = _tick_to_frame(stage.case, reference_cuts[0])
    true_exit_frame = _tick_to_frame(stage.case, reference_cuts[-1])
    true_dwell = true_exit_frame - true_onset_frame
    branch_idx = stage.candidate_dwells_pulses.index(true_dwell)
    p_pair = posterior[true_onset_frame][stage.branch_entry_states[branch_idx]]
    p_onset = sum(posterior[true_onset_frame][e] for e in stage.branch_entry_states)
    p_exit = posterior[true_exit_frame][stage.final_state + 1]
    best = max(
        ((posterior[t][entry], t, i) for i, entry in enumerate(stage.branch_entry_states)
         for t in stage.supported_starts),
        key=lambda item: (item[0], -item[1], -item[2]),
    )
    prob, t, i = best
    exit_f = min(t + stage.candidate_dwells_pulses[i], stage.gap[1] - 1)
    onset_tick = pulse.tick(t)
    exit_tick = pulse.tick(exit_f)
    return {
        "p_true_pair": p_pair, "p_true_onset": p_onset, "p_true_exit": p_exit,
        "pair_map_onset_tick": onset_tick, "pair_map_exit_tick": exit_tick,
        "pair_map_dwell_quarters": stage.candidate_dwells_pulses[i] / steps,
        "pair_map_probability": prob,
        "pair_map_exact": onset_tick == reference_cuts[0] and exit_tick == reference_cuts[-1],
    }


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)
    spec = load_extended_exit_model()
    items, uniform, metric = _load_datasets(spec, seeds)
    works = sorted(items)

    l2 = float(spec["l2_penalty"])
    cap = float(spec["max_log_odds"])
    folds = {
        "old4_nonneg_loo": _fit_folds(uniform, 4, l2, cap, True),
        "extended10_nonneg_loo": _fit_folds(uniform, 10, l2, cap, True),
        "extended10_signed_loo": _fit_folds(uniform, 10, l2, cap, False),
        "extended10_nonneg_metric_loo": _fit_folds(metric, 10, l2, cap, True),
    }

    if preflight:
        payload = {"freeze": freeze, "works": {}}
        for wid in works:
            rows = []
            for seed, case in items[wid]["cases"]:
                q = spec | {"exit_" + name + "_weight": 0.0 for name in FEATURE_NAMES}
                stage = prepare_extended_calibrated_dwell_stage(
                    case, items[wid]["cue"], q, DWELL_SETS[wid],
                    excerpt_start_tick=items[wid]["work"]["excerpt"][0],
                    onset_prior_mode="flat", dwell_prior_mode="uniform",
                    use_symbolic_exit=False, mode_name="preflight",
                )
                rows.append({
                    "seed": seed, "support_frames": stage.supported_starts,
                    "state_count": len(stage.packet["prior"]),
                    "exit_candidates": len(range(stage.gap[0] + min(stage.candidate_dwells_pulses), stage.gap[1])),
                })
            payload["works"][wid] = rows
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", payload)
        print("Preflight OK:", {wid: rows[0]["state_count"] for wid, rows in payload["works"].items()})
        return

    jobs, job_meta = [], []
    for wid in works:
        info = items[wid]
        ex0 = info["work"]["excerpt"][0]
        for seed, case in info["cases"]:
            for arm in ARMS:
                if arm in ("flat_attack", "flat_metric"):
                    stage_spec = spec | {"exit_" + name + "_weight": 0.0 for name in FEATURE_NAMES}
                    prior_mode = "metric" if arm == "flat_metric" else "uniform"
                    stage = prepare_extended_calibrated_dwell_stage(
                        case, info["cue"], stage_spec, DWELL_SETS[wid], excerpt_start_tick=ex0,
                        onset_prior_mode="flat", dwell_prior_mode=prior_mode,
                        use_symbolic_exit=False, mode_name=arm,
                    )
                    sample = None
                    fit_kind = None
                else:
                    fold_weights = folds[arm][wid]["weights"]
                    stage_spec = spec | {"exit_" + name + "_weight": float(fold_weights.get(name, 0.0)) for name in FEATURE_NAMES}
                    prior_mode = "metric" if arm == "extended10_nonneg_metric_loo" else "uniform"
                    stage = prepare_extended_calibrated_dwell_stage(
                        case, info["cue"], stage_spec, DWELL_SETS[wid], excerpt_start_tick=ex0,
                        onset_prior_mode="flat", dwell_prior_mode=prior_mode,
                        use_symbolic_exit=True, mode_name=arm,
                    )
                    source = metric if prior_mode == "metric" else uniform
                    sample = next(s for s in source[wid] if s["seed"] == seed)
                    fit_kind = arm
                job_meta.append((len(jobs), arm, wid, seed, stage, list(info["ref_cuts"]), fit_kind, sample))
                jobs.append(stage.packet)
    print(f"Dispatching {len(jobs)} native RxInfer extended-exit chains...", flush=True)
    raw = infer_semi_markov_batch(jobs)
    posteriors = [item["posterior"] for item in raw["results"]]
    rows = []
    max_fb = 0.0
    max_closed_native = 0.0
    for idx, arm, wid, seed, stage, ref_cuts, fit_kind, sample in job_meta:
        posterior = posteriors[idx]
        summary = summarize_calibrated_dwell(stage, posterior, [ref_cuts[0], ref_cuts[-1]])
        max_fb = max(max_fb, summary["native_max_error"])
        pair = _pair_metrics(stage, posterior, ref_cuts)
        row = {
            "work": wid, "seed": seed, "arm": arm,
            "true_dwell_quarters": float(sum(items[wid]["cue"].dwell_quarters)),
            "exact": summary["exact"],
            "cut_ticks": summary["cut_ticks"],
            "cut_errors_quarters": summary["cut_errors_quarters"],
            "map_dwell_quarters": summary["map_dwell_quarters"],
            "expected_dwell_quarters": summary["expected_dwell_quarters"],
            "dwell_entropy_bits": summary["dwell_entropy_bits"],
            "native_max_error": summary["native_max_error"],
            **pair,
        }
        if fit_kind:
            weights = folds[fit_kind][wid]["weights"]
            probs = extended_pair_probs(sample, weights, cap)
            closed_p = probs[sample["target_index"]]
            err = abs(closed_p - row["p_true_pair"])
            max_closed_native = max(max_closed_native, err)
            row["conditional_logit_p_true_pair"] = closed_p
            row["conditional_logit_vs_native_error"] = err
            row["weights"] = weights
        rows.append(row)

    summary = {}
    for arm in ARMS:
        by_work = {}
        for wid in works:
            wr = [r for r in rows if r["arm"] == arm and r["work"] == wid]
            by_work[wid] = {
                "masks": len(wr),
                "exact": sum(bool(r["exact"]) for r in wr),
                "pair_map_exact": sum(bool(r["pair_map_exact"]) for r in wr),
                "mean_p_true_pair": mean(r["p_true_pair"] for r in wr),
                "mean_p_true_onset": mean(r["p_true_onset"] for r in wr),
                "mean_p_true_exit": mean(r["p_true_exit"] for r in wr),
                "mean_abs_cut_error_quarters": mean(abs(e) for r in wr for e in r["cut_errors_quarters"]),
                "mean_dwell_entropy_bits": mean(r["dwell_entropy_bits"] for r in wr),
            }
        summary[arm] = by_work

    report = {
        "schema": "gnn-domain-music/extended-exit-cues-benchmark-v1",
        "native_runtime": raw["runtime"],
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb,
        "max_conditional_logit_vs_native_error": max_closed_native,
        "model": {k: v for k, v in spec.items() if k != "sha256"} | {"sha256": spec["sha256"]},
        "feature_names": list(FEATURE_NAMES),
        "new_features": list(NEW_EXIT_FEATURES),
        "folds": folds,
        "summary": summary,
        "rows": rows,
        "protocol": {
            "hypothesis": "The chopin-op28-4-return negative was caused by the original four features conflicting across works (true exit attack z negative in Chopin but positive in Bach); prospective multi-scale features pc8/atk8/act4/rest4 may separate the return exit without losing Bach.",
            "primary": "extended10_nonneg_loo: fresh-only leave-one-work-out nonnegative conditional logit on 10 visible features, L2=1.0, uniform dwell prior",
            "baselines": "flat_attack and flat_metric (no symbolic exit), old4_nonneg_loo (reproduced four-feature negative), signed ablation",
            "verification": "closed-form conditional-logit true-pair probability compared to native RxInfer calibrated posterior for every learned chain",
            "historical_separation": "no historical comparator enters this fresh-only 4-work calibrated-dwell cohort",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_fb,
        "max_conditional_logit_vs_native_error": max_closed_native,
        "summary": summary,
    })
    save_json(output / "extended-exit-weights.json", {
        "schema": "gnn-domain-music/extended-exit-weights-receipt-v1",
        "seeds": list(seeds), "folds": folds,
        "feature_names": list(FEATURE_NAMES),
    })
    print(f"Done: {len(jobs)} native chains; max FB={max_fb:.3e}; max closed/native={max_closed_native:.3e}")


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
