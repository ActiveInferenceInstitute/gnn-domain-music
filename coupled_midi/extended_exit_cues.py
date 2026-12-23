"""Extended multi-scale visible exit features and calibrated dwell stage."""

from dataclasses import replace
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import _locate_gap
from coupled_midi.calibrated_dwell import (
    CalibratedDwellStage, _metric_dwell_prior,
)
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, _standardize, _visible_window_stats, _jaccard_novelty,
    extract_symbolic_features,
)
from coupled_midi.learned_weights import build_exit_sample
from coupled_midi.tempo_gate import HERE
from run import assignments, read_sections

NEW_EXIT_FEATURES = ("act4", "atk8", "atk16", "pc8", "pc16", "rest4")
FEATURE_NAMES = tuple(FEATURE_FAMILIES) + NEW_EXIT_FEATURES


def load_extended_exit_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "extended_exit_cues.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "attack_gain", "bar_multiple_bonus", "half_bar_bonus", "quarter_bonus",
        "l2_penalty", "nonnegative", "max_log_odds", "window_pulses",
        "extended_windows", "calibration_folds",
    }
    if (sections["GNNSection"] != ["ExtendedExitCuesDwellSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not params["l2_penalty"] > 0
            or not isinstance(params["nonnegative"], bool)
            or params["calibration_folds"] != "leave_one_work_out"
            or list(params["extended_windows"]) != [2, 4, 8, 16]):
        raise ValueError("Unsupported extended exit-cue graph")
    return params | {"sha256": digest}


def extract_extended_exit_features(case, frames, steps):
    """Extract ten symbolic exit features strictly from visible note cues."""
    ratio = case.notes.steps // steps
    raw = extract_symbolic_features(case, frames, window_pulses=4)
    for name in NEW_EXIT_FEATURES:
        raw[name] = {}

    def active_presence(start, stop):
        lo = max(0, start)
        hi = min(case.pulse.size, stop)
        cells = 0
        active = 0
        present = 0
        total_lanes = 0
        for lane in case.cues.values():
            segment = lane[lo * ratio:hi * ratio]
            values = [value for value in segment if value is not None]
            cells += len(values)
            active += sum(1 for value in values if value)
            present += 1 if any(values) else 0
            total_lanes += 1
        return active / max(1, cells), present / max(1, total_lanes)

    for t in frames:
        for window, key in ((8, "atk8"), (16, "atk16")):
            d_prev, _, _ = _visible_window_stats(case, t - window, t, ratio)
            d_next, _, _ = _visible_window_stats(case, t, t + window, ratio)
            raw[key][t] = abs(d_next - d_prev)
        a_prev, p_prev = active_presence(t - 4, t)
        a_next, p_next = active_presence(t, t + 4)
        raw["act4"][t] = abs(a_next - a_prev)
        raw["rest4"][t] = abs(p_next - p_prev)
        for window, key in ((8, "pc8"), (16, "pc16")):
            _, _, pc_prev = _visible_window_stats(case, t - window, t, ratio)
            _, _, pc_next = _visible_window_stats(case, t, t + window, ratio)
            raw[key][t] = _jaccard_novelty(pc_prev, pc_next)
    z = {name: _standardize(raw[name]) for name in FEATURE_NAMES}
    return z, raw


def build_extended_exit_sample(
    case, cue, dwell_spec, candidate_dwells_quarters, reference_cuts, *,
    work_id, cohort, seed, excerpt_start_tick, dwell_prior_mode="uniform",
):
    base_sample = build_exit_sample(
        case, cue, dwell_spec, candidate_dwells_quarters, reference_cuts,
        work_id=work_id, cohort=cohort, seed=seed,
        excerpt_start_tick=excerpt_start_tick, dwell_prior_mode=dwell_prior_mode,
    )
    steps = case.pulse.steps
    dwells_p = []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        dwells_p.append(int(fp))
    min_d = min(dwells_p)
    gap = _locate_gap(case, cue.rates_bpm, min_d, 2)
    begin, end = gap
    exit_candidates = list(range(begin + min_d, end))
    z, raw = extract_extended_exit_features(case, exit_candidates, steps)
    pairs = []
    for pair in base_sample["pairs"]:
        e = pair["exit_frame"]
        pairs.append(pair | {"features": [z[name][e] for name in FEATURE_NAMES]})
    return {
        **base_sample,
        "pairs": pairs,
        "feature_names": list(FEATURE_NAMES),
        "exit_candidates_ticks": [case.pulse.tick(t) for t in exit_candidates],
        "raw_features_by_tick": {
            name: {str(case.pulse.tick(t)): raw[name][t] for t in exit_candidates}
            for name in FEATURE_NAMES
        },
    }


def fit_generic_conditional_logit(samples, *, l2=1.0, nonnegative=True, max_log_odds=1.5,
                                  max_iter=4000, tolerance=1e-10):
    dimension = len(samples[0]["feature_names"])
    rows = []
    for sample in samples:
        rows.append((
            [pair["base_log_weight"] for pair in sample["pairs"]],
            [pair["features"] for pair in sample["pairs"]],
            sample["target_index"],
        ))

    def objective_grad(weights):
        gradient = [l2 * w for w in weights]
        objective = 0.5 * l2 * sum(w * w for w in weights)
        for base, features, target in rows:
            raw = [sum(w * x for w, x in zip(weights, f, strict=True)) for f in features]
            clipped = [max(-max_log_odds, min(max_log_odds, value)) for value in raw]
            scores = [b + c for b, c in zip(base, clipped, strict=True)]
            peak = max(scores)
            log_z = peak + math.log(sum(math.exp(score - peak) for score in scores))
            objective += (log_z - scores[target]) / len(rows)
            probs = [math.exp(score - log_z) for score in scores]
            for k in range(dimension):
                mean = sum(
                    prob * f[k]
                    for prob, f, value in zip(probs, features, raw, strict=True)
                    if -max_log_odds < value < max_log_odds
                )
                et = features[target][k] if -max_log_odds < raw[target] < max_log_odds else 0.0
                gradient[k] += (mean - et) / len(rows)
        return objective, gradient

    weights = [0.0] * dimension
    objective, gradient = objective_grad(weights)
    step = 1.0
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        candidate = [
            max(0.0, w - step * g) if nonnegative else w - step * g
            for w, g in zip(weights, gradient, strict=True)
        ]
        delta = [c - w for c, w in zip(candidate, weights, strict=True)]
        if max(abs(d) for d in delta) < tolerance:
            weights, objective, gradient = candidate, *objective_grad(candidate)
            converged = True
            break
        new_objective, new_gradient = objective_grad(candidate)
        directional = sum(g * d for g, d in zip(gradient, delta, strict=True))
        quad = sum(d * d for d in delta)
        if new_objective <= objective + directional + quad / (2.0 * step) + 1e-15:
            weights, objective, gradient = candidate, new_objective, new_gradient
            step *= 1.1
        else:
            step *= 0.5
            if step < 1e-15:
                break
    return {
        "weights": {name: float(w) for name, w in zip(samples[0]["feature_names"], weights, strict=True)},
        "weight_vector": weights,
        "feature_names": list(samples[0]["feature_names"]),
        "l2": float(l2), "nonnegative": bool(nonnegative), "max_log_odds": float(max_log_odds),
        "training_masks": len(rows), "objective": float(objective),
        "iterations": iterations, "converged": converged or max(abs(g) for g in gradient) < 1e-7,
    }


def extended_pair_probs(sample, weights_by_name, max_log_odds=1.5):
    names = sample["feature_names"]
    weights = [float(weights_by_name.get(name, 0.0)) for name in names]
    scores = []
    for pair in sample["pairs"]:
        raw = sum(w * x for w, x in zip(weights, pair["features"], strict=True))
        scores.append(pair["base_log_weight"] + max(-max_log_odds, min(max_log_odds, raw)))
    peak = max(scores)
    values = [math.exp(score - peak) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def prepare_extended_calibrated_dwell_stage(
    case, cue, spec, candidate_dwells_quarters, *,
    excerpt_start_tick, onset_prior_mode, dwell_prior_mode, use_symbolic_exit,
    mode_name, override_gap=None,
):
    """Exact calibrated-dwell stage with arbitrary-weight extended exit features."""
    steps = case.pulse.steps
    dwells_p = []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        if fp.denominator != 1 or fp <= 0:
            raise ValueError("Candidate dwell must lie on the pulse grid")
        dwells_p.append(int(fp))
    min_d = min(dwells_p)
    gap = override_gap if override_gap is not None else _locate_gap(case, cue.rates_bpm, min_d, 2)
    begin, end = gap
    candidates = list(range(begin, end - min_d))
    local8 = (cue.eight_bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % (8 * cue.bar_length)
    period8 = 8 * cue.bar_length * steps
    if period8.denominator == 1:
        compatible = [t for t in candidates if t % period8 == local8 * steps]
        supported = compatible if 0 < len(compatible) < len(candidates) else candidates
        eight_applied = 0 < len(compatible) < len(candidates)
    else:
        supported = candidates
        eight_applied = False

    if dwell_prior_mode == "uniform":
        prior_weights = [1.0 / len(dwells_p)] * len(dwells_p)
    elif dwell_prior_mode == "metric":
        prior_weights = _metric_dwell_prior(candidate_dwells_quarters, cue.bar_length, spec)
    else:
        raise ValueError(f"Unsupported dwell_prior_mode: {dwell_prior_mode}")

    labels = [f"Initial · {cue.rates_bpm[0]:g} BPM"]
    branch_entries, branch_ranges = [], []
    cursor = 2
    for d in dwells_p:
        start = cursor
        branch_entries.append(start + 1)
        for s_idx in range(1, d + 1):
            labels.append(f"d={d / steps:g}q · {cue.rates_bpm[1]:g} BPM · {s_idx}/{d}")
        cursor += 2 * d
        branch_ranges.append((start, cursor))
    final = cursor
    labels.append(f"Final · {cue.rates_bpm[-1]:g} BPM")
    size = final + 2

    base = [[0.0] * size for _ in range(size)]
    for (start, _), d in zip(branch_ranges, dwells_p, strict=True):
        for s_idx in range(d):
            steady = start + 2 * s_idx
            change = steady + 1
            dest = start + 2 * (s_idx + 1) if s_idx + 1 < d else final + 1
            base[dest][steady] = base[dest][change] = 1.0
    base[final][final] = base[final][final + 1] = 1.0

    exit_weights = None
    exit_candidates = list(range(begin + min_d, end))
    if use_symbolic_exit and len(exit_candidates) >= 2:
        z, _ = extract_extended_exit_features(case, exit_candidates, steps)
        cap = float(spec["max_log_odds"])
        feature_weights = {name: float(spec.get(f"exit_{name}_weight", 0.0)) for name in FEATURE_NAMES}
        exit_weights = {}
        for t in exit_candidates:
            score = sum(feature_weights[name] * z[name][t] for name in FEATURE_NAMES)
            exit_weights[t] = math.exp(max(-cap, min(cap, score)))

    ratio = case.notes.steps // steps
    support_set = set(supported)
    entry_set = set(branch_entries)
    rows = []
    for t in range(case.pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1.0 + float(spec["attack_gain"]) * visible.count(1) / max(1, len(visible))
        if t < begin:
            allowed = (0,)
        elif t >= end:
            allowed = (final,)
        elif t == end - 1:
            allowed = (final, final + 1)
        else:
            allowed = range(size)
        row = [(attack if state % 2 else 1.0) if state in allowed else 0.0 for state in range(size)]
        if t not in support_set:
            for e in entry_set:
                row[e] = 0.0
        if exit_weights is not None and t in exit_weights:
            row[final + 1] *= exit_weights[t]
        peak = max(row)
        rows.append([value * (1.8 / peak) for value in row] if peak > 1.8 else row)

    if onset_prior_mode == "geometric":
        q = float(spec["advance_probability"]) if "advance_probability" in spec else 0.14
        mat = [r.copy() for r in base]
        for s in (0, 1):
            mat[0][s] = 1.0 - q
            for e, pi in zip(branch_entries, prior_weights, strict=True):
                mat[e][s] = q * pi
        packet = {"prior": [1.0] + [0.0] * (size - 1), "transition": mat, "likelihoods": rows}
    elif onset_prior_mode == "flat":
        sorted_s = sorted(supported)
        remaining = {t: len(sorted_s) - i for i, t in enumerate(sorted_s)}
        transitions = []
        for t in range(1, case.pulse.size):
            mat = [r.copy() for r in base]
            if t in remaining:
                h = 1.0 / remaining[t]
                for s in (0, 1):
                    mat[0][s] = 1.0 - h
                    for e, pi in zip(branch_entries, prior_weights, strict=True):
                        mat[e][s] = h * pi
            else:
                mat[0][0] = mat[0][1] = 1.0
            transitions.append(mat)
        packet = {"prior": [1.0] + [0.0] * (size - 1), "transitions": transitions, "likelihoods": rows}
    else:
        raise ValueError(f"Unsupported onset_prior_mode: {onset_prior_mode}")

    return CalibratedDwellStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm,
        candidate_dwells_pulses=dwells_p, branch_entry_states=branch_entries,
        final_state=final, stage_labels=labels, supported_starts=supported,
        dwell_prior=prior_weights, mode_name=mode_name, eight_bar_applied=eight_applied,
    )
