"""Leave-one-work-out learned symbolic onset and exit-cue weight benchmark."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE
from coupled_midi.calibrated_dwell import load_calibrated_dwell_model, prepare_calibrated_dwell_stage, summarize_calibrated_dwell
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.flat_prior import load_flat_onset_model, prepare_flat_contextual_stage, summarize_flat_result
from coupled_midi.flat_prior_benchmark import DWELL_SETS, _load_study_items, infer_semi_markov_batch
from coupled_midi.learned_weights import (
    build_exit_sample, build_onset_sample, conditional_logit_probs, evaluate_exit_sample,
    evaluate_onset_sample, fit_conditional_logit, load_learned_exit_model, load_learned_onset_model,
)
from coupled_midi.tempo_gate import HERE
from real_midi.engine import load_models
from real_midi.study import parse_seeds, save_json, sha
from run import PROJECT

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "learned-weights-protocol.json"
LAMBDA_GRID = (0.1, 0.5, 1.0, 2.0, 5.0)


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        Path(__file__).resolve(),
        HERE / "learned_weights.py",
        HERE / "models/learned_context_weights.gnn.md",
        HERE / "models/learned_exit_weights.gnn.md",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/learned-weights-protocol-v1",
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


def _load_datasets(flat_spec, dwell_spec, seeds):
    base_specs = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base_specs, seeds)
    onset_data = {}
    exit_data = {}
    meta = {}
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        wid = work["id"]
        meta[wid] = {
            "cohort": cohort,
            "steps_per_quarter": steps,
            "rates_bpm": [float(x) for x in cue.rates_bpm],
            "dwell_quarters": [float(x) for x in cue.dwell_quarters],
            "reference_cuts": list(ref_cuts),
            "excerpt": list(work["excerpt"]),
        }
        onset_data[wid] = [
            build_onset_sample(
                case, cue, flat_spec, ref_cuts, work_id=wid, cohort=cohort, seed=seed,
                excerpt_start_tick=work["excerpt"][0],
            )
            for seed, case in cases
        ]
        if wid in DWELL_SETS:
            exit_data[wid] = [
                build_exit_sample(
                    case, cue, dwell_spec, DWELL_SETS[wid], ref_cuts, work_id=wid, cohort=cohort,
                    seed=seed, excerpt_start_tick=work["excerpt"][0],
                )
                for seed, case in cases
            ]
    return fresh, hist, onset_data, exit_data, meta


def _fit_weights(samples, *, kind, l2, nonnegative, max_log_odds):
    fit = fit_conditional_logit(
        samples, l2=l2, nonnegative=nonnegative, max_log_odds=max_log_odds, kind=kind
    )
    return fit


def _fold_models(onset_data, exit_data, meta, learned_onset, learned_exit):
    """Assemble fresh-only LOO folds plus external all-fresh weights and pooled sensitivity."""
    onset_fresh_informative = sorted(
        wid for wid, rows in onset_data.items()
        if meta[wid]["cohort"] == "fresh" and any(not row["trivial"] for row in rows)
    )
    exit_fresh_works = sorted(wid for wid in exit_data if meta[wid]["cohort"] == "fresh")
    l2 = float(learned_onset["l2_penalty"])
    cap = float(learned_onset["max_log_odds"])
    exit_l2 = float(learned_exit["l2_penalty"])
    exit_cap = float(learned_exit["max_log_odds"])

    onset_folds = {}
    for nonnegative, label in ((True, "nonneg"), (False, "signed")):
        folds = {}
        for held in onset_fresh_informative:
            training = [s for wid in onset_fresh_informative if wid != held for s in onset_data[wid]]
            folds[held] = _fit_weights(
                training, kind="onset", l2=l2, nonnegative=nonnegative, max_log_odds=cap
            )
        all_fresh_training = [s for wid in onset_fresh_informative for s in onset_data[wid]]
        folds["__all_fresh__"] = _fit_weights(
            all_fresh_training, kind="onset", l2=l2, nonnegative=nonnegative, max_log_odds=cap
        )
        onset_folds[label] = folds

    exit_folds = {}
    for nonnegative, label in ((True, "nonneg"), (False, "signed")):
        folds = {}
        for held in exit_fresh_works:
            training = [s for wid in exit_fresh_works if wid != held for s in exit_data[wid]]
            folds[held] = _fit_weights(
                training, kind="exit", l2=exit_l2, nonnegative=nonnegative, max_log_odds=exit_cap
            )
        folds["__all_fresh__"] = _fit_weights(
            [s for wid in exit_fresh_works for s in exit_data[wid]],
            kind="exit", l2=exit_l2, nonnegative=nonnegative, max_log_odds=exit_cap,
        )
        exit_folds[label] = folds

    # Secondary diagnostic only: pooled LOO across all informative works (never primary).
    pooled_onset = {}
    informative_all = sorted(
        wid for wid, rows in onset_data.items() if any(not row["trivial"] for row in rows)
    )
    for held in informative_all:
        training = [s for wid in informative_all if wid != held for s in onset_data[wid]]
        pooled_onset[held] = _fit_weights(
            training, kind="onset", l2=l2, nonnegative=True, max_log_odds=cap
        )
    return onset_fresh_informative, exit_fresh_works, onset_folds, exit_folds, pooled_onset


def _write_fit(fit):
    return {
        "weights": fit["weights"],
        "l2": fit["l2"],
        "nonnegative": fit["nonnegative"],
        "max_log_odds": fit["max_log_odds"],
        "training_masks": fit["training_masks"],
        "objective": fit["objective"],
        "iterations": fit["iterations"],
        "converged": fit["converged"],
    }


def _lambda_sensitivity(onset_data, onset_fresh_informative, meta, max_log_odds):
    table = {}
    for l2 in LAMBDA_GRID:
        rows = {"fresh_loo": {}, "historical_external": {}, "pooled_secondary": {}}
        for held in onset_fresh_informative:
            training = [s for wid in onset_fresh_informative if wid != held for s in onset_data[wid]]
            fit = _fit_weights(training, kind="onset", l2=l2, nonnegative=True, max_log_odds=max_log_odds)
            evals = [evaluate_onset_sample(s, fit["weight_vector"], max_log_odds) for s in onset_data[held]]
            rows["fresh_loo"][held] = {
                "weights": fit["weights"],
                "exact": sum(e["exact"] for e in evals),
                "masks": len(evals),
                "mean_prob_true": mean(e["prob_true"] for e in evals),
            }
        all_fresh = [s for wid in onset_fresh_informative for s in onset_data[wid]]
        fit_all = _fit_weights(all_fresh, kind="onset", l2=l2, nonnegative=True, max_log_odds=max_log_odds)
        for wid, cohort_meta in sorted(meta.items()):
            if cohort_meta["cohort"] != "historical_extended_comparator":
                continue
            evals = [evaluate_onset_sample(s, fit_all["weight_vector"], max_log_odds) for s in onset_data[wid]]
            rows["historical_external"][wid] = {
                "exact": sum(e["exact"] for e in evals),
                "masks": len(evals),
                "mean_prob_true": mean(e["prob_true"] for e in evals),
            }
        informative_all = sorted(
            wid for wid, rr in onset_data.items() if any(not row["trivial"] for row in rr)
        )
        for held in informative_all:
            training = [s for wid in informative_all if wid != held for s in onset_data[wid]]
            fit = _fit_weights(training, kind="onset", l2=l2, nonnegative=True, max_log_odds=max_log_odds)
            evals = [evaluate_onset_sample(s, fit["weight_vector"], max_log_odds) for s in onset_data[held]]
            rows["pooled_secondary"][held] = {
                "exact": sum(e["exact"] for e in evals),
                "masks": len(evals),
                "mean_prob_true": mean(e["prob_true"] for e in evals),
            }
        table[f"{l2:g}"] = rows
    return table


def _contextual_stage(case, cue, flat_spec, *, excerpt_start_tick, weights, active_families, max_log_odds):
    spec = dict(flat_spec)
    for family in FEATURE_FAMILIES:
        spec[f"{family}_weight"] = float(weights[family])
    spec["max_log_odds"] = float(max_log_odds)
    return prepare_flat_contextual_stage(
        case, cue, spec, excerpt_start_tick=excerpt_start_tick,
        active_families=tuple(active_families), use_contextual=True,
    )


def _calibrated_stage(case, cue, dwell_spec, dwells, *, excerpt_start_tick, weights, dwell_prior_mode, max_log_odds):
    spec = dict(dwell_spec)
    for family in FEATURE_FAMILIES:
        spec[f"exit_{family}_weight"] = float(weights[family])
    spec["max_log_odds"] = float(max_log_odds)
    use_exit = any(abs(float(weights[family])) > 0.0 for family in FEATURE_FAMILIES)
    return prepare_calibrated_dwell_stage(
        case, cue, spec, dwells, excerpt_start_tick=excerpt_start_tick,
        onset_prior_mode="flat", dwell_prior_mode=dwell_prior_mode,
        use_symbolic_exit=use_exit, mode_name=f"learned_flat_{dwell_prior_mode}",
    )


def _tick_to_frame(case, tick):
    for t in range(case.pulse.size):
        if case.pulse.tick(t) == tick:
            return t
    raise ValueError(f"Tick {tick} is not on the pulse grid")


def _exit_native_metrics(stage, posterior, excluded_work=None):
    """Exact pair/onset/exit posterior masses from a calibrated-dwell native posterior."""
    steps = stage.case.pulse.steps
    branch_masses = [sum(row[e] for row in posterior) for e in stage.branch_entry_states]
    total = sum(branch_masses)
    dwell_post = {f"{d / steps:g}": m / total for d, m in zip(stage.candidate_dwells_pulses, branch_masses, strict=True)}
    map_idx = max(range(len(branch_masses)), key=lambda i: (branch_masses[i], -i))
    # Joint (onset, branch) map
    best = max(
        ((posterior[t][entry], t, i) for i, entry in enumerate(stage.branch_entry_states)
         for t in stage.supported_starts),
        key=lambda item: (item[0], -item[1], -item[2]),
    )
    joint_prob, joint_t, joint_i = best
    pulse = stage.case.pulse
    return {
        "dwell_posterior": dwell_post,
        "dwell_entropy_bits": -sum(p * math.log2(p) for p in dwell_post.values() if p > 0),
        "map_dwell_quarters": stage.candidate_dwells_pulses[map_idx] / steps,
        "joint_map_onset_tick": pulse.tick(joint_t),
        "joint_map_exit_tick": pulse.tick(joint_t + stage.candidate_dwells_pulses[joint_i]),
        "joint_map_dwell_quarters": stage.candidate_dwells_pulses[joint_i] / steps,
        "joint_map_probability": joint_prob,
    }


def _posterior_pair_metrics(stage, posterior, reference_cuts):
    pulse = stage.case.pulse
    steps = pulse.steps
    true_onset_frame = _tick_to_frame(stage.case, reference_cuts[0])
    true_exit_frame = _tick_to_frame(stage.case, reference_cuts[-1])
    true_dwell_pulses = true_exit_frame - true_onset_frame
    branch_idx = stage.candidate_dwells_pulses.index(true_dwell_pulses)
    p_true_pair = posterior[true_onset_frame][stage.branch_entry_states[branch_idx]]
    p_true_onset = sum(posterior[true_onset_frame][entry] for entry in stage.branch_entry_states)
    p_true_exit = posterior[true_exit_frame][stage.final_state + 1]
    best = max(
        ((posterior[t][entry], t, i) for i, entry in enumerate(stage.branch_entry_states)
         for t in stage.supported_starts),
        key=lambda item: (item[0], -item[1], -item[2]),
    )
    prob, t, i = best
    exit_f = t + stage.candidate_dwells_pulses[i]
    pair_map_onset = pulse.tick(t)
    pair_map_exit = pulse.tick(min(exit_f, stage.gap[1] - 1))
    return {
        "p_true_pair": p_true_pair,
        "p_true_onset": p_true_onset,
        "p_true_exit": p_true_exit,
        "pair_map_onset_tick": pair_map_onset,
        "pair_map_exit_tick": pair_map_exit,
        "pair_map_dwell_quarters": stage.candidate_dwells_pulses[i] / steps,
        "pair_map_probability": prob,
        "pair_map_exact": pair_map_onset == reference_cuts[0] and pair_map_exit == reference_cuts[-1],
        "true_pair_rank": 1 + sum(
            1 for tt in stage.supported_starts
            for ii, entry in enumerate(stage.branch_entry_states)
            if posterior[tt][entry] > p_true_pair + 1e-15
        ),
    }


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag, midi_only):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)

    flat_spec = load_flat_onset_model()
    dwell_spec = load_calibrated_dwell_model()
    learned_onset = load_learned_onset_model()
    learned_exit = load_learned_exit_model()
    fresh, hist, onset_data, exit_data, meta = _load_datasets(flat_spec, dwell_spec, seeds)
    cases_by_work = {work["id"]: cases for _, work, _, _, _, cases, _ in fresh + hist}
    cue_by_work = {work["id"]: cue for _, work, _, _, cue, _, _ in fresh + hist}
    ref_by_work = {work["id"]: ref_cuts for _, work, _, ref_cuts, _, _, _ in fresh + hist}

    onset_fresh_info, exit_fresh_works, onset_folds, exit_folds, pooled_onset = _fold_models(
        onset_data, exit_data, meta, learned_onset, learned_exit
    )

    if preflight:
        out = {
            "freeze": freeze,
            "onset_fresh_informative_works": onset_fresh_info,
            "exit_fresh_works": exit_fresh_works,
            "onset_folds": {label: {wid: _write_fit(fit) for wid, fit in folds.items()} for label, folds in onset_folds.items()},
            "exit_folds": {label: {wid: _write_fit(fit) for wid, fit in folds.items()} for label, folds in exit_folds.items()},
            "support_counts": {
                wid: [len(s["support_ticks"]) for s in rows] for wid, rows in sorted(onset_data.items())
            },
            "exit_pair_counts": {wid: [len(s["pairs"]) for s in rows] for wid, rows in sorted(exit_data.items())},
        }
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", out)
        print(f"Preflight OK: {len(onset_data)} onset works, {len(exit_data)} exit works, "
              f"fresh informative onset folds={onset_fresh_info}, exit folds={exit_fresh_works}")
        return

    # ---------- Native onset chains ----------
    onset_arms = ["flat_8b", "hand_full", "hand_only_attack", "learned_nonneg_loo", "learned_signed_loo"]
    hand_weights = {family: float(flat_spec[f"{family}_weight"]) for family in FEATURE_FAMILIES}
    zero_weights = {family: 0.0 for family in FEATURE_FAMILIES}
    onset_jobs = []
    onset_meta = []
    max_cl_native_err = 0.0
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        fold_nonneg = onset_folds["nonneg"].get(wid) or onset_folds["nonneg"]["__all_fresh__"]
        fold_signed = onset_folds["signed"].get(wid) or onset_folds["signed"]["__all_fresh__"]
        for seed, case in cases:
            sample = next(s for s in onset_data[wid] if s["seed"] == seed)
            arms = {
                "flat_8b": (zero_weights, (), None, None),
                "hand_full": (hand_weights, FEATURE_FAMILIES, flat_spec["max_log_odds"], "hand_full"),
                "hand_only_attack": (hand_weights, ("attack",), flat_spec["max_log_odds"], "hand_only_attack"),
                "learned_nonneg_loo": (
                    fold_nonneg["weights"], FEATURE_FAMILIES, learned_onset["max_log_odds"], "learned_nonneg",
                ),
                "learned_signed_loo": (
                    fold_signed["weights"], FEATURE_FAMILIES, learned_onset["max_log_odds"], "learned_signed",
                ),
            }
            for arm in onset_arms:
                weights, active, max_lo, fit_kind = arms[arm]
                if arm == "flat_8b":
                    stage = prepare_flat_contextual_stage(
                        case, cue, flat_spec, excerpt_start_tick=ex0, use_contextual=False
                    )
                else:
                    stage = _contextual_stage(
                        case, cue, flat_spec, excerpt_start_tick=ex0, weights=weights,
                        active_families=active, max_log_odds=max_lo,
                    )
                idx = len(onset_jobs)
                onset_jobs.append(stage.packet)
                onset_meta.append((idx, arm, wid, cohort, seed, stage, ref_cuts, fit_kind, weights, max_lo))
                # Compare conditional-logit closed form against native posterior later
    print(f"Dispatching {len(onset_jobs)} native RxInfer onset chains...", flush=True)
    onset_raw = infer_semi_markov_batch(onset_jobs)
    runtime = onset_raw["runtime"]
    onset_posteriors = [row["posterior"] for row in onset_raw["results"]]
    max_fb_err = 0.0
    onset_rows = []
    for idx, arm, wid, cohort, seed, stage, ref_cuts, fit_kind, weights, max_lo in onset_meta:
        posterior = onset_posteriors[idx]
        summary = summarize_flat_result(stage, posterior, ref_cuts)
        max_fb_err = max(max_fb_err, summary["native_max_error"])
        row = {
            "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
            "exact": summary["exact"],
            "cut_errors_quarters": summary["cut_errors_quarters"],
            "p_true": summary["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
            "entropy_bits": summary["entropy_bits"],
            "top_mode_mass": summary["top_mode_mass"],
            "native_max_error": summary["native_max_error"],
        }
        if fit_kind:
            sample = next(s for s in onset_data[wid] if s["seed"] == seed)
            closed = conditional_logit_probs(sample, [float(weights[f]) for f in FEATURE_FAMILIES], max_lo)
            closed_p = closed[sample["target_index"]] if fit_kind in ("learned_nonneg", "learned_signed") else None
            if closed_p is not None:
                err = abs(closed_p - row["p_true"])
                max_cl_native_err = max(max_cl_native_err, err)
                row["conditional_logit_p_true"] = closed_p
                row["conditional_logit_vs_native_error"] = err
                row["weights"] = {family: float(weights[family]) for family in FEATURE_FAMILIES}
        onset_rows.append(row)

    # ---------- Native exit chains ----------
    exit_arms = [
        "flat_attack", "flat_metric", "hand_symbolic_exit", "hand_metric_symbolic",
        "learned_nonneg_exit_loo", "learned_signed_exit_loo", "learned_nonneg_metric_loo",
    ]
    exit_weights_hand = {family: float(dwell_spec[f"exit_{family}_weight"]) for family in FEATURE_FAMILIES}
    exit_jobs = []
    exit_meta = []
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        wid = work["id"]
        if wid not in exit_data:
            continue
        ex0 = work["excerpt"][0]
        fold_nonneg = exit_folds["nonneg"].get(wid) or exit_folds["nonneg"]["__all_fresh__"]
        fold_signed = exit_folds["signed"].get(wid) or exit_folds["signed"]["__all_fresh__"]
        for seed, case in cases:
            sample = next(s for s in exit_data[wid] if s["seed"] == seed)
            arm_specs = {
                "flat_attack": (zero_weights, "uniform", False, None, None),
                "flat_metric": (zero_weights, "metric", False, None, None),
                "hand_symbolic_exit": (exit_weights_hand, "uniform", True, dwell_spec["max_log_odds"], "hand"),
                "hand_metric_symbolic": (exit_weights_hand, "metric", True, dwell_spec["max_log_odds"], "hand"),
                "learned_nonneg_exit_loo": (
                    fold_nonneg["weights"], "uniform", True, learned_exit["max_log_odds"], "learned_nonneg",
                ),
                "learned_signed_exit_loo": (
                    fold_signed["weights"], "uniform", True, learned_exit["max_log_odds"], "learned_signed",
                ),
                "learned_nonneg_metric_loo": (
                    fold_nonneg["weights"], "metric", True, learned_exit["max_log_odds"], "learned_nonneg",
                ),
            }
            for arm in exit_arms:
                weights, prior_mode, use_exit, max_lo, fit_kind = arm_specs[arm]
                spec = dict(dwell_spec)
                for family in FEATURE_FAMILIES:
                    spec[f"exit_{family}_weight"] = float(weights[family])
                if max_lo is not None:
                    spec["max_log_odds"] = float(max_lo)
                stage = prepare_calibrated_dwell_stage(
                    case, cue, spec, DWELL_SETS[wid], excerpt_start_tick=ex0,
                    onset_prior_mode="flat", dwell_prior_mode=prior_mode,
                    use_symbolic_exit=use_exit, mode_name=arm,
                )
                idx = len(exit_jobs)
                exit_jobs.append(stage.packet)
                exit_meta.append((idx, arm, wid, cohort, seed, stage, ref_cuts, fit_kind, weights, max_lo, sample))
    print(f"Dispatching {len(exit_jobs)} native RxInfer exit/dwell chains...", flush=True)
    exit_raw = infer_semi_markov_batch(exit_jobs)
    exit_posteriors = [row["posterior"] for row in exit_raw["results"]]
    exit_rows = []
    for idx, arm, wid, cohort, seed, stage, ref_cuts, fit_kind, weights, max_lo, sample in exit_meta:
        posterior = exit_posteriors[idx]
        ref_pair = [ref_cuts[0], ref_cuts[-1]]
        summary = summarize_calibrated_dwell(stage, posterior, ref_pair)
        max_fb_err = max(max_fb_err, summary["native_max_error"])
        pair = _posterior_pair_metrics(stage, posterior, ref_cuts)
        native_extra = _exit_native_metrics(stage, posterior)
        row = {
            "work": wid, "cohort": cohort, "seed": seed, "arm": arm,
            "mode": summary["mode"],
            "exact": summary["exact"],
            "cut_errors_quarters": summary["cut_errors_quarters"],
            "cut_ticks": summary["cut_ticks"],
            "map_dwell_quarters": summary["map_dwell_quarters"],
            "expected_dwell_quarters": summary["expected_dwell_quarters"],
            "dwell_entropy_bits": summary["dwell_entropy_bits"],
            "native_max_error": summary["native_max_error"],
            **pair,
            **native_extra,
        }
        if fit_kind and arm in ("learned_nonneg_exit_loo", "learned_signed_exit_loo"):
            closed = evaluate_exit_sample(sample, [float(weights[f]) for f in FEATURE_FAMILIES], max_lo)
            err = abs(closed["prob_true_pair"] - row["p_true_pair"])
            max_cl_native_err = max(max_cl_native_err, err)
            row["conditional_logit_p_true_pair"] = closed["prob_true_pair"]
            row["conditional_logit_vs_native_error"] = err
        if fit_kind:
            row["weights"] = {family: float(weights[family]) for family in FEATURE_FAMILIES}
        exit_rows.append(row)

    def _summarize(rows, key="arm"):
        out = {}
        for arm in sorted({r[key] for r in rows}):
            arm_rows = [r for r in rows if r[key] == arm]
            works = {}
            for wid in sorted({r["work"] for r in arm_rows}):
                wr = [r for r in arm_rows if r["work"] == wid]
                entry = {
                    "masks": len(wr),
                    "exact": sum(bool(r["exact"]) for r in wr),
                }
                if "p_true" in wr[0]:
                    entry["mean_p_true"] = mean(r["p_true"] for r in wr)
                if "p_true_pair" in wr[0]:
                    entry.update({
                        "pair_map_exact": sum(bool(r["pair_map_exact"]) for r in wr),
                        "mean_p_true_pair": mean(r["p_true_pair"] for r in wr),
                        "mean_p_true_onset": mean(r["p_true_onset"] for r in wr),
                        "mean_p_true_exit": mean(r["p_true_exit"] for r in wr),
                        "mean_dwell_entropy_bits": mean(r["dwell_entropy_bits"] for r in wr),
                    })
                works[wid] = entry
            out[arm] = works
        return out

    onset_summary = _summarize(onset_rows)
    exit_summary = _summarize(exit_rows)
    lambda_table = _lambda_sensitivity(onset_data, onset_fresh_info, meta, learned_onset["max_log_odds"])

    # Conditional-logit closed-form diagnostics per fold (no native needed)
    onset_closed_form = {}
    for arm_label, folds in (("learned_nonneg_loo", onset_folds["nonneg"]), ("learned_signed_loo", onset_folds["signed"])):
        by_work = {}
        for wid, rows in sorted(onset_data.items()):
            cohort = meta[wid]["cohort"]
            fit = folds.get(wid) or folds["__all_fresh__"]
            if cohort == "fresh" and wid not in folds:
                # Non-informative fresh works have one support candidate; fit is unused but kept deterministic.
                pass
            evals = [evaluate_onset_sample(s, fit["weight_vector"], learned_onset["max_log_odds"]) for s in rows]
            by_work[wid] = {
                "weights": fit["weights"] if wid in folds else folds["__all_fresh__"]["weights"],
                "exact": sum(e["exact"] for e in evals),
                "masks": len(evals),
                "mean_prob_true": mean(e["prob_true"] for e in evals),
                "fold": "held_out" if wid in folds else "all_fresh_external" if cohort != "fresh" else "all_fresh_trivial_support",
            }
        onset_closed_form[arm_label] = by_work

    exit_closed_form = {}
    for arm_label, folds in (("learned_nonneg_exit_loo", exit_folds["nonneg"]), ("learned_signed_exit_loo", exit_folds["signed"])):
        by_work = {}
        for wid, rows in sorted(exit_data.items()):
            fit = folds.get(wid) or folds["__all_fresh__"]
            evals = [evaluate_exit_sample(s, fit["weight_vector"], learned_exit["max_log_odds"]) for s in rows]
            by_work[wid] = {
                "weights": fit["weights"] if wid in folds else folds["__all_fresh__"]["weights"],
                "exact_pair": sum(e["exact_pair"] for e in evals),
                "exact_exit": sum(e["exact_exit"] for e in evals),
                "masks": len(evals),
                "mean_prob_true_pair": mean(e["prob_true_pair"] for e in evals),
                "fold": "held_out" if wid in folds else "all_fresh",
            }
        exit_closed_form[arm_label] = by_work

    pooled_onset_report = {}
    for held, fit in sorted(pooled_onset.items()):
        evals = [evaluate_onset_sample(s, fit["weight_vector"], learned_onset["max_log_odds"]) for s in onset_data[held]]
        pooled_onset_report[held] = {
            "weights": fit["weights"],
            "exact": sum(e["exact"] for e in evals),
            "masks": len(evals),
            "mean_prob_true": mean(e["prob_true"] for e in evals),
        }

    report = {
        "schema": "gnn-domain-music/learned-weights-benchmark-v1",
        "native_runtime": runtime,
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(onset_jobs) + len(exit_jobs),
        "native_chain_counts": {"onset": len(onset_jobs), "exit": len(exit_jobs)},
        "max_inhomogeneous_fb_error": max_fb_err,
        "max_conditional_logit_vs_native_error": max_cl_native_err,
        "protocol": {
            "primary_onset": "fresh-only leave-one-work-out nonnegative conditional logit, L2=1.0, all four symbolic families; historical extended comparators use all-fresh weights and are reported separately",
            "primary_exit": "fresh-only leave-one-work-out nonnegative conditional logit over valid (onset, dwell) pair posteriors, L2=1.0, uniform dwell prior",
            "constraint": "nonnegative weights declared before evaluation; signed unconstrained weights are a negative ablation",
            "selection": "no test-label tuning; lambda sensitivity table reported for transparency",
            "historical_separation": "schumann-op25-24* and schubert-d328* never enter fresh training or fresh summaries",
            "features": list(FEATURE_FAMILIES),
        },
        "folds": {
            "onset_fresh_informative_works": onset_fresh_info,
            "exit_fresh_works": exit_fresh_works,
            "onset": {label: {wid: _write_fit(fit) for wid, fit in folds.items()} for label, folds in onset_folds.items()},
            "exit": {label: {wid: _write_fit(fit) for wid, fit in folds.items()} for label, folds in exit_folds.items()},
        },
        "models": {
            "flat_onset": {"sha256": flat_spec["sha256"], "weights": hand_weights},
            "calibrated_dwell": {"sha256": dwell_spec["sha256"], "exit_weights": exit_weights_hand},
            "learned_onset": {k: v for k, v in learned_onset.items() if k != "sha256"} | {"sha256": learned_onset["sha256"]},
            "learned_exit": {k: v for k, v in learned_exit.items() if k != "sha256"} | {"sha256": learned_exit["sha256"]},
        },
        "work_meta": meta,
        "onset_summary": onset_summary,
        "onset_rows": onset_rows,
        "onset_conditional_logit_summary": onset_closed_form,
        "onset_lambda_sensitivity": lambda_table,
        "onset_pooled_loo_secondary": pooled_onset_report,
        "exit_summary": exit_summary,
        "exit_rows": exit_rows,
        "exit_conditional_logit_summary": exit_closed_form,
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "learned-weights.json", {
        "schema": "gnn-domain-music/learned-weights-receipt-v1",
        "seeds": list(seeds),
        "folds": report["folds"],
        "models": report["models"],
    })
    save_json(output / "statistics.json", {
        "total_native_chains": report["total_native_chains"],
        "max_inhomogeneous_fb_error": max_fb_err,
        "max_conditional_logit_vs_native_error": max_cl_native_err,
        "onset_summary": onset_summary,
        "exit_summary": exit_summary,
    })
    print(f"Done: {report['total_native_chains']} native RxInfer chains; max FB error={max_fb_err:.3e}; "
          f"max closed-form/native error={max_cl_native_err:.3e}")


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
