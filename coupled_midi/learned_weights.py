"""Leave-one-work-out learned symbolic onset and exit-cue weights.

Pure-stdlib conditional-logit calibration over the exact flat-prior and
2-cut calibrated-dwell pair models. All fields come from visible cues only.
"""

from dataclasses import dataclass
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import _locate_gap
from coupled_midi.calibrated_dwell import _metric_dwell_prior
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, _standardize, extract_symbolic_features,
)
from coupled_midi.flat_prior import prepare_flat_contextual_stage
from coupled_midi.tempo_gate import HERE
from run import assignments, read_sections


ATTACK_GAIN_BASE = 0.18


def load_learned_onset_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "learned_context_weights.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "l2_penalty", "nonnegative", "max_log_odds", "window_pulses",
        "entry_state_index", "calibration_folds",
    }
    if (sections["GNNSection"] != ["LearnedContextWeightsSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not params["l2_penalty"] > 0
            or not isinstance(params["nonnegative"], bool)
            or params["entry_state_index"] != 3
            or params["calibration_folds"] != "leave_one_work_out"):
        raise ValueError("Unsupported learned context-weight graph")
    return params | {"sha256": digest}


def load_learned_exit_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "learned_exit_weights.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "attack_gain", "bar_multiple_bonus", "half_bar_bonus", "quarter_bonus",
        "l2_penalty", "nonnegative", "max_log_odds", "window_pulses",
        "calibration_folds",
    }
    if (sections["GNNSection"] != ["LearnedExitWeightsDwellSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not params["l2_penalty"] > 0
            or not isinstance(params["nonnegative"], bool)
            or params["calibration_folds"] != "leave_one_work_out"):
        raise ValueError("Unsupported learned exit-weight graph")
    return params | {"sha256": digest}


def attack_factors(case, steps, attack_gain):
    """Visible attack-boundary factor exactly as used by the flat/calibrated packets."""
    ratio = case.notes.steps // steps
    values = []
    for t in range(case.pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        values.append(1.0 + attack_gain * visible.count(1) / max(1, len(visible)))
    return values


def _log_attack(attacks, frame):
    return math.log(attacks[min(len(attacks) - 1, max(0, frame))])


def build_onset_sample(case, cue, flat_spec, reference_cuts, *, work_id, cohort, seed, excerpt_start_tick):
    """Build one exact conditional-logit sample for an eight-bar-alias onset stage."""
    stage = prepare_flat_contextual_stage(
        case, cue, flat_spec, excerpt_start_tick=excerpt_start_tick, use_contextual=False
    )
    support = list(stage.supported_starts)
    ticks = [case.pulse.tick(t) for t in support]
    true_tick = reference_cuts[0]
    if true_tick not in ticks:
        raise ValueError(f"True onset tick {true_tick} not in eight-bar support {ticks}")
    target = ticks.index(true_tick)
    window = int(flat_spec["window_pulses"])
    raw = extract_symbolic_features(case, support, window_pulses=window)
    z = {family: _standardize(raw[family]) for family in FEATURE_FAMILIES}
    features = [[z[family][t] for family in FEATURE_FAMILIES] for t in support]
    attacks = attack_factors(case, case.pulse.steps, ATTACK_GAIN_BASE)
    base_log_weights = [
        sum(_log_attack(attacks, t + offset) for offset in stage.offsets)
        for t in support
    ]
    return {
        "work": work_id,
        "cohort": cohort,
        "seed": seed,
        "support_ticks": ticks,
        "features": features,
        "base_log_weights": base_log_weights,
        "target_index": target,
        "trivial": len(support) == 1,
        "gap_ticks": [case.pulse.tick(stage.gap[0]), case.pulse.tick(stage.gap[1])],
        "cut_state_starts": list(stage.cut_states),
    }


def build_exit_sample(
    case, cue, dwell_spec, candidate_dwells_quarters, reference_cuts, *,
    work_id, cohort, seed, excerpt_start_tick, dwell_prior_mode="uniform",
):
    """Build one exact conditional-logit sample over valid (onset, dwell) calibrated pairs."""
    steps = case.pulse.steps
    dwells_p = []
    dwells_q = []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        if fp.denominator != 1 or fp <= 0:
            raise ValueError(f"Candidate dwell {dq}q does not lie on the pulse grid")
        dwells_p.append(int(fp))
        dwells_q.append(float(dq))
    min_d = min(dwells_p)
    gap = _locate_gap(case, cue.rates_bpm, min_d, 2)
    begin, end = gap
    candidates = list(range(begin, end - min_d))
    local8 = (cue.eight_bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % (8 * cue.bar_length)
    period8 = 8 * cue.bar_length * steps
    if period8.denominator == 1:
        compatible = [t for t in candidates if t % period8 == local8 * steps]
        supported = compatible if 0 < len(compatible) < len(candidates) else candidates
    else:
        supported = candidates
    exit_candidates = list(range(begin + min_d, end))
    window = int(dwell_spec["window_pulses"])
    raw = extract_symbolic_features(case, exit_candidates, window_pulses=window)
    z = {family: _standardize(raw[family]) for family in FEATURE_FAMILIES}
    attacks = attack_factors(case, steps, float(dwell_spec["attack_gain"]))
    if dwell_prior_mode == "uniform":
        prior = [1.0 / len(dwells_p)] * len(dwells_p)
    elif dwell_prior_mode == "metric":
        prior = _metric_dwell_prior(candidate_dwells_quarters, cue.bar_length, dwell_spec)
    else:
        raise ValueError(f"Unsupported dwell_prior_mode: {dwell_prior_mode}")
    pairs = []
    for t in supported:
        for d, dq, pi in zip(dwells_p, dwells_q, prior, strict=True):
            e = t + d
            if e >= end or e not in exit_candidates:
                continue
            pairs.append({
                "onset_frame": t,
                "onset_tick": case.pulse.tick(t),
                "dwell_quarters": dq,
                "dwell_pulses": d,
                "exit_frame": e,
                "exit_tick": case.pulse.tick(e),
                "features": [z[family][e] for family in FEATURE_FAMILIES],
                "base_log_weight": _log_attack(attacks, t) + _log_attack(attacks, e) + math.log(pi),
            })
    matches = [
        i for i, pair in enumerate(pairs)
        if pair["onset_tick"] == reference_cuts[0] and pair["exit_tick"] == reference_cuts[-1]
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one true (onset, exit) pair for {work_id} seed {seed}, matched {len(matches)}"
        )
    return {
        "work": work_id,
        "cohort": cohort,
        "seed": seed,
        "pairs": pairs,
        "target_index": matches[0],
        "true_dwell_quarters": float(sum(Fraction(str(x)) for x in cue.dwell_quarters)),
        "dwell_prior_mode": dwell_prior_mode,
        "gap_ticks": [case.pulse.tick(begin), case.pulse.tick(end)],
    }


def _scores(sample, weights, cap, key="features"):
    out = []
    for base, features in zip(sample["base_log_weights"], sample[key], strict=True):
        raw = sum(w * x for w, x in zip(weights, features, strict=True))
        out.append(base + max(-cap, min(cap, raw)))
    return out


def _softmax(scores):
    peak = max(scores)
    values = [math.exp(score - peak) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def conditional_logit_probs(sample, weights, max_log_odds=1.5):
    """Exact flat-prior/calibrated-dwell posterior over candidates for given weights."""
    return _softmax(_scores(sample, weights, max_log_odds))


def _onset_training_rows(samples):
    rows = []
    for sample in samples:
        if sample["trivial"]:
            continue
        rows.append((sample["base_log_weights"], sample["features"], sample["target_index"]))
    return rows


def _exit_training_rows(samples):
    rows = []
    for sample in samples:
        pairs = sample["pairs"]
        rows.append((
            [pair["base_log_weight"] for pair in pairs],
            [pair["features"] for pair in pairs],
            sample["target_index"],
        ))
    return rows


def _objective_grad(rows, weights, l2, cap):
    dimension = len(weights)
    gradient = [l2 * w for w in weights]
    objective = 0.5 * l2 * sum(w * w for w in weights)
    for base, features, target in rows:
        raw = [sum(w * x for w, x in zip(weights, f, strict=True)) for f in features]
        clipped = [max(-cap, min(cap, value)) for value in raw]
        scores = [b + c for b, c in zip(base, clipped, strict=True)]
        peak = max(scores)
        log_z = peak + math.log(sum(math.exp(score - peak) for score in scores))
        objective += (log_z - scores[target]) / len(rows)
        probs = [math.exp(score - log_z) for score in scores]
        for k in range(dimension):
            mean = 0.0
            for prob, f, value in zip(probs, features, raw, strict=True):
                if -cap < value < cap:
                    mean += prob * f[k]
            et = features[target][k] if -cap < raw[target] < cap else 0.0
            gradient[k] += (mean - et) / len(rows)
    return objective, gradient


def fit_conditional_logit(samples, *, l2=1.0, nonnegative=False, max_log_odds=1.5,
                          max_iter=4000, tolerance=1e-10, kind="onset"):
    """Minimize the exact convex L2-regularized conditional-logit objective."""
    rows = _onset_training_rows(samples) if kind == "onset" else _exit_training_rows(samples)
    if not rows:
        raise ValueError("No informative training rows for conditional-logit fit")
    weights = [0.0] * len(FEATURE_FAMILIES)
    objective, gradient = _objective_grad(rows, weights, l2, max_log_odds)
    step = 1.0
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        candidate = [
            max(0.0, w - step * g) if nonnegative else w - step * g
            for w, g in zip(weights, gradient, strict=True)
        ]
        delta = [c - w for c, w in zip(candidate, weights, strict=True)]
        projected = [
            (w - max(0.0, w - step * g)) if nonnegative else (step * g)
            for w, g in zip(weights, gradient, strict=True)
        ]
        if max(abs(x) for x in projected) / max(1.0, step) < tolerance:
            converged = True
            break
        new_objective, new_gradient = _objective_grad(rows, candidate, l2, max_log_odds)
        directional = sum(g * d for g, d in zip(gradient, delta, strict=True))
        quad = sum(d * d for d in delta)
        if new_objective <= objective + directional + quad / (2.0 * step) + 1e-15:
            weights, objective, gradient = candidate, new_objective, new_gradient
            step *= 1.1
            if max(abs(d) for d in delta) < tolerance:
                converged = True
                break
        else:
            step *= 0.5
            if step < 1e-15:
                break
    return {
        "weights": {family: float(w) for family, w in zip(FEATURE_FAMILIES, weights, strict=True)},
        "weight_vector": weights,
        "l2": float(l2),
        "nonnegative": bool(nonnegative),
        "max_log_odds": float(max_log_odds),
        "training_masks": len(rows),
        "objective": float(objective),
        "gradient": [float(g) for g in gradient],
        "iterations": iterations,
        "converged": converged or max(abs(g) for g in gradient) < 1e-7,
    }


def evaluate_onset_sample(sample, weight_vector, max_log_odds=1.5):
    probs = conditional_logit_probs(sample, weight_vector, max_log_odds)
    target = sample["target_index"]
    best = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return {
        "predicted_tick": sample["support_ticks"][best],
        "true_tick": sample["support_ticks"][target],
        "exact": best == target,
        "prob_true": probs[target],
        "prob_map": probs[best],
        "entropy_bits": -sum(p * math.log2(p) for p in probs if p > 0.0),
    }


def evaluate_exit_sample(sample, weight_vector, max_log_odds=1.5):
    pairs = sample["pairs"]
    base = [pair["base_log_weight"] for pair in pairs]
    features = [pair["features"] for pair in pairs]
    probs = _softmax(_scores({"base_log_weights": base, "features": features}, weight_vector, max_log_odds))
    target = sample["target_index"]
    best = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return {
        "predicted_onset_tick": pairs[best]["onset_tick"],
        "predicted_exit_tick": pairs[best]["exit_tick"],
        "predicted_dwell_quarters": pairs[best]["dwell_quarters"],
        "true_onset_tick": pairs[target]["onset_tick"],
        "true_exit_tick": pairs[target]["exit_tick"],
        "true_dwell_quarters": pairs[target]["dwell_quarters"],
        "exact_pair": best == target,
        "exact_exit": pairs[best]["exit_tick"] == pairs[target]["exit_tick"],
        "prob_true_pair": probs[target],
        "prob_map_pair": probs[best],
        "entropy_bits": -sum(p * math.log2(p) for p in probs if p > 0.0),
    }


def weight_vector(fit_result):
    return list(fit_result["weight_vector"])


def summarize_fold_evaluations(rows, key="exact"):
    by_work = {}
    for row in rows:
        item = by_work.setdefault(row["work"], {"masks": 0, "exact": 0, "prob_true": [], "rows": []})
        item["masks"] += 1
        item["exact"] += int(bool(row[key]))
        item["prob_true"].append(float(row["prob_true"]))
        item["rows"].append(row)
    summary = {}
    for work in sorted(by_work):
        item = by_work[work]
        summary[work] = {
            "masks": item["masks"],
            "exact": item["exact"],
            "mean_prob_true": sum(item["prob_true"]) / len(item["prob_true"]),
        }
    return summary
