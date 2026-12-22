"""Extended onset features, nested sparse selection, and long-dwell context."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import _compatible_starts, _locate_gap
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.extended_exit_cues import (
    FEATURE_NAMES, NEW_EXIT_FEATURES, extended_pair_probs,
    extract_extended_exit_features, fit_generic_conditional_logit,
)
from coupled_midi.flat_prior import FlatStage, build_flat_onset_packet
from coupled_midi.extended_exit_cues_benchmark import _slice_sample
from coupled_midi.learned_weights import build_onset_sample
from coupled_midi.long_dwell import LongDwellStage, prepare_long_dwell_stage
from coupled_midi.tempo_gate import HERE
from run import assignments, read_sections

CANDIDATE_FEATURES = tuple(NEW_EXIT_FEATURES)


def load_extended_onset_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "extended_onset_context.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "l2_penalty", "nonnegative", "max_log_odds", "window_pulses",
        "candidate_features", "entry_state_index", "calibration_folds",
    }
    if (sections["GNNSection"] != ["ExtendedOnsetContextSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not params["l2_penalty"] > 0
            or not isinstance(params["nonnegative"], bool)
            or params["entry_state_index"] != 3
            or params["calibration_folds"] != "nested_leave_one_work_out"
            or list(params["candidate_features"]) != list(CANDIDATE_FEATURES)):
        raise ValueError("Unsupported extended onset context graph")
    return params | {"sha256": digest}


def build_extended_onset_sample(case, cue, flat_spec, reference_cuts, *, work_id, cohort, seed,
                                excerpt_start_tick):
    """Build a conditional-logit sample with all ten extended onset features."""
    base = build_onset_sample(
        case, cue, flat_spec, reference_cuts, work_id=work_id, cohort=cohort,
        seed=seed, excerpt_start_tick=excerpt_start_tick,
    )
    frames = []
    for tick in base["support_ticks"]:
        frame = next((t for t in range(case.pulse.size) if case.pulse.tick(t) == tick), None)
        if frame is None:
            raise ValueError(f"Support tick {tick} not on pulse grid")
        frames.append(frame)
    z, raw = extract_extended_exit_features(case, frames, case.pulse.steps)
    pairs = [
        {
            "base_log_weight": base_weight,
            "features": [z[name][frame] for name in FEATURE_NAMES],
        }
        for base_weight, frame in zip(base["base_log_weights"], frames, strict=True)
    ]
    return {
        "work": work_id, "cohort": cohort, "seed": seed,
        "pairs": pairs, "feature_names": list(FEATURE_NAMES),
        "target_index": base["target_index"], "trivial": base["trivial"],
        "support_ticks": base["support_ticks"],
        "raw_features_by_tick": {
            name: {str(case.pulse.tick(t)): raw[name][t] for t in frames}
            for name in FEATURE_NAMES
        },
    }


def evaluate_onset_sample(sample, weights, max_log_odds=1.5):
    probs = extended_pair_probs(sample, weights, max_log_odds)
    target = sample["target_index"]
    best = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return {
        "predicted_tick": sample["support_ticks"][best],
        "true_tick": sample["support_ticks"][target],
        "exact": best == target,
        "prob_true": probs[target],
    }


def _fit_single_feature(samples, feature_index, *, l2, max_log_odds, nonnegative=True):
    name = FEATURE_NAMES[feature_index]
    trimmed = [_slice_sample(s, 4) for s in samples]
    # Keep only chosen feature by constructing one-feature slices directly
    one = []
    for sample in samples:
        one.append({
            **sample,
            "feature_names": [name],
            "pairs": [
                {"base_log_weight": pair["base_log_weight"], "features": [pair["features"][feature_index]]}
                for pair in sample["pairs"]
            ],
        })
    return fit_generic_conditional_logit(one, l2=l2, nonnegative=nonnegative, max_log_odds=max_log_odds)


def _single_feature_inner_score(by_work, feature_index, *, l2, max_log_odds, nonnegative=True):
    """Inner leave-one-work-out exact count and mean p(true) for one feature."""
    works = sorted(by_work)
    exact_total = 0
    masks_total = 0
    p_sum = 0.0
    for held in works:
        training = [sample for wid in works if wid != held for sample in by_work[wid] if not sample["trivial"]]
        if not training:
            continue
        fit = _fit_single_feature(training, feature_index, l2=l2, max_log_odds=max_log_odds, nonnegative=nonnegative)
        weights = fit["weights"]
        for sample in by_work[held]:
            if sample["trivial"]:
                continue
            result = evaluate_onset_sample(sample, weights, max_log_odds)
            exact_total += int(result["exact"])
            p_sum += result["prob_true"]
            masks_total += 1
    return {
        "feature": FEATURE_NAMES[feature_index],
        "inner_exact": exact_total,
        "inner_masks": masks_total,
        "inner_mean_prob_true": p_sum / masks_total if masks_total else 0.0,
    }


def nested_sparse_feature_fit(by_work, *, l2, max_log_odds, nonnegative=True):
    """Select one prospective feature by inner LOO on training works only, then fit it."""
    candidates = [FEATURE_NAMES.index(name) for name in CANDIDATE_FEATURES]
    scores = [
        _single_feature_inner_score(by_work, idx, l2=l2, max_log_odds=max_log_odds, nonnegative=nonnegative)
        for idx in candidates
    ]
    # Deterministic tie-break: higher inner exact, higher inner mean p, earlier declared candidate order.
    best_index = max(
        range(len(scores)),
        key=lambda i: (scores[i]["inner_exact"], scores[i]["inner_mean_prob_true"], -i),
    )
    chosen_name = scores[best_index]["feature"]
    chosen_index = FEATURE_NAMES.index(chosen_name)
    training = [sample for wid in sorted(by_work) for sample in by_work[wid] if not sample["trivial"]]
    fit = _fit_single_feature(training, chosen_index, l2=l2, max_log_odds=max_log_odds, nonnegative=nonnegative)
    weights = {name: 0.0 for name in FEATURE_NAMES}
    weights[chosen_name] = float(fit["weights"][chosen_name])
    return {
        "selected_feature": chosen_name,
        "weights": weights,
        "weight_value": float(fit["weights"][chosen_name]),
        "inner_candidates": scores,
        "inner_chosen_score": scores[best_index],
        "l2": float(l2), "nonnegative": bool(nonnegative), "max_log_odds": float(max_log_odds),
        "training_masks": fit["training_masks"], "objective": fit["objective"],
        "iterations": fit["iterations"], "converged": fit["converged"],
    }


def fit_joint_weights(samples, feature_count, *, l2, max_log_odds, nonnegative=True):
    trimmed = [_slice_sample(s, feature_count) for s in samples]
    fit = fit_generic_conditional_logit(trimmed, l2=l2, nonnegative=nonnegative, max_log_odds=max_log_odds)
    weights = {name: 0.0 for name in FEATURE_NAMES}
    for name, value in fit["weights"].items():
        weights[name] = float(value)
    return {
        "selected_feature": None, "weights": weights,
        "l2": float(l2), "nonnegative": bool(nonnegative), "max_log_odds": float(max_log_odds),
        "training_masks": fit["training_masks"], "objective": fit["objective"],
        "iterations": fit["iterations"], "converged": fit["converged"],
    }


def prepare_extended_flat_onset_stage(case, cue, flat_spec, weights, *, excerpt_start_tick):
    """Flat telescoping onset stage with arbitrary extended-feature context weights."""
    steps = case.pulse.steps
    ppq = case.score.ppq
    dwell_pulses = [int(length * steps) for length in cue.dwell_quarters]
    total_dwell = sum(dwell_pulses)
    gap = _locate_gap(case, cue.rates_bpm, total_dwell, 2)
    begin, end = gap
    candidates = list(range(begin, end - total_dwell))
    q_starts, _, _ = _compatible_starts(candidates, steps, Fraction(1), cue.quarter_phase, excerpt_start_tick, ppq)
    b_starts, _, _ = _compatible_starts(q_starts, steps, cue.bar_length, cue.bar_phase, excerpt_start_tick, ppq)
    c_starts, _, _ = _compatible_starts(b_starts, steps, 2 * cue.bar_length, cue.two_bar_phase, excerpt_start_tick, ppq)
    f_starts, _, _ = _compatible_starts(c_starts, steps, 4 * cue.bar_length, cue.four_bar_phase, excerpt_start_tick, ppq)
    e_starts, _, ok8 = _compatible_starts(f_starts, steps, 8 * cue.bar_length, cue.eight_bar_phase, excerpt_start_tick, ppq)
    support = e_starts if (ok8 and e_starts) else f_starts
    if not support:
        raise ValueError("No supported onset starts")
    z, raw = extract_extended_exit_features(case, support, steps)
    cap = float(flat_spec.get("max_log_odds", 1.5))
    entry_weights = {}
    log_odds = {}
    for t in support:
        score = sum(float(weights.get(name, 0.0)) * z[name][t] for name in FEATURE_NAMES)
        clipped = max(-cap, min(cap, score))
        log_odds[t] = clipped
        entry_weights[t] = math.exp(clipped)
    packet, offsets, labels, cuts = build_flat_onset_packet(
        case, gap, cue.rates_bpm, dwell_pulses, support, 0.18, entry_weights=entry_weights,
    )
    rules = []
    for t in range(case.pulse.size):
        if t not in support:
            rules.append("Zeroed by flat eight-bar onset hazard schedule (A_t[3,0]=0)")
        else:
            rules.append(f"Flat prior 1/{len(support)} * extended context exp({log_odds[t]:+.3f})")
    return FlatStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm, offsets=offsets,
        stage_labels=labels, cut_states=cuts, candidate_starts=candidates,
        four_bar_starts=f_starts, eight_bar_starts=e_starts, supported_starts=support,
        entry_rules=rules, level="extended_flat_context", fallback_reason=None,
        diagnostics={
            "log_odds_by_tick": {str(case.pulse.tick(t)): v for t, v in log_odds.items()},
            "z_features_by_tick": {
                name: {str(case.pulse.tick(t)): z[name][t] for t in support}
                for name in FEATURE_NAMES
            },
        },
    )


def prepare_long_dwell_context_stage(case, cue, long_spec, weights, *, excerpt_start_tick,
                                     onset_prior_mode="flat", max_log_odds=1.5):
    """Long-dwell compressed stage with extended visible entry-context weights."""
    base = prepare_long_dwell_stage(
        case, cue, long_spec, excerpt_start_tick=excerpt_start_tick,
        onset_prior_mode=onset_prior_mode,
    )
    z, raw = extract_extended_exit_features(case, base.supported_starts, case.pulse.steps)
    packet = deepcopy(base.packet)
    log_odds = {}
    cap = float(max_log_odds)
    for t0 in base.supported_starts:
        score = sum(float(weights.get(name, 0.0)) * z[name][t0] for name in FEATURE_NAMES)
        clipped = max(-cap, min(cap, score))
        log_odds[t0] = clipped
        entry_state = base.onset_segment_states[t0][0]
        packet["likelihoods"][t0][entry_state] *= math.exp(clipped)
        peak = max(packet["likelihoods"][t0])
        if peak > 1.8:
            packet["likelihoods"][t0] = [value * (1.8 / peak) for value in packet["likelihoods"][t0]]
    stage = replace(base, packet=packet, level="long_dwell_extended_context")
    stage.diagnostics = {
        "log_odds_by_tick": {str(case.pulse.tick(t)): value for t, value in log_odds.items()},
        "z_features_by_tick": {
            name: {str(case.pulse.tick(t)): z[name][t] for t in base.supported_starts}
            for name in FEATURE_NAMES
        },
    }
    return stage
