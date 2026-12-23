"""Time-inhomogeneous flat-onset-prior HMM, contextual disambiguation, and soft alignment."""

from dataclasses import dataclass
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import (
    _compatible_starts, _locate_gap, entropy_bits, onset_distribution,
)
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, _standardize, extract_symbolic_features,
)
from coupled_midi.tempo_gate import HERE
from coupled_midi.uncertain_alignment import _circular_distance
from real_midi import engine
from run import assignments, read_sections


def load_flat_onset_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "flat_onset_prior.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if sections["GNNSection"] != ["FlatOnsetPriorSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]:
        raise ValueError("Unsupported flat onset prior graph")
    return params | {"sha256": digest}


def load_flat_soft_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "flat_soft_alignment.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if sections["GNNSection"] != ["FlatSoftAlignmentSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]:
        raise ValueError("Unsupported flat soft alignment graph")
    return params | {"sha256": digest}


def _norm(vec):
    total = sum(vec)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Invalid categorical vector during forward-backward audit")
    return [v / total for v in vec]


def inhomogeneous_posterior_check(packet, posterior, tolerance=1e-6):
    """Independent Python normalized forward-backward oracle for homogeneous or time-varying A_t."""
    prior = packet["prior"]
    likes = packet["likelihoods"]
    n = len(likes)
    states = len(prior)
    if "transitions" in packet:
        trans_list = packet["transitions"]
        if len(trans_list) != n - 1:
            raise ValueError(f"Expected {n - 1} transitions, got {len(trans_list)}")
    else:
        trans_list = [packet["transition"]] * (n - 1)

    for idx, mat in enumerate(trans_list):
        for j in range(states):
            col_sum = sum(mat[i][j] for i in range(states))
            if abs(col_sum - 1.0) > 1e-11:
                raise ValueError(f"Transition {idx} column {j} sums to {col_sum}")

    fwd = [_norm([p * e for p, e in zip(prior, likes[0], strict=True)])]
    for t in range(1, n):
        A = trans_list[t - 1]
        row = likes[t]
        prev = fwd[-1]
        fwd.append(_norm([
            row[i] * sum(A[i][j] * prev[j] for j in range(states))
            for i in range(states)
        ]))
    bwd = [[1.0] * states]
    for t in range(n - 1, 0, -1):
        A = trans_list[t - 1]
        row = likes[t]
        nxt = bwd[-1]
        bwd.append(_norm([
            sum(A[i][j] * row[i] * nxt[i] for i in range(states))
            for j in range(states)
        ]))
    max_err = 0.0
    for alpha, beta, got in zip(fwd, reversed(bwd), posterior, strict=True):
        oracle = _norm([a * b for a, b in zip(alpha, beta, strict=True)])
        err = max(abs(a - b) for a, b in zip(oracle, got, strict=True))
        if err > max_err:
            max_err = err
    if max_err > tolerance:
        raise ValueError(f"Inhomogeneous posterior audit error {max_err:.3e} exceeds {tolerance:.3e}")
    return max_err


def _build_flat_transitions(n, size, final, cuts, support):
    """Build exact telescoping hazard transitions yielding P(onset = t) = 1 / |support|."""
    sorted_s = sorted(support)
    if not sorted_s or sorted_s[0] <= 0:
        raise ValueError("Flat onset support must be non-empty and start after pulse 0")
    remaining = {}
    for idx, t in enumerate(sorted_s):
        remaining[t] = len(sorted_s) - idx

    # Precompute base deterministic body transitions
    base = [[0.0] * size for _ in range(size)]
    for state in range(2, final, 2):
        dest = state + 2
        dest += dest in cuts
        base[dest][state] = base[dest][state + 1] = 1.0
    base[final][final] = base[final][final + 1] = 1.0

    transitions = []
    for t in range(1, n):
        mat = [row.copy() for row in base]
        if t in remaining:
            k = remaining[t]
            h = 1.0 / k
            mat[0][0] = mat[0][1] = 1.0 - h
            mat[3][0] = mat[3][1] = h
        else:
            mat[0][0] = mat[0][1] = 1.0
            mat[3][0] = mat[3][1] = 0.0
        transitions.append(mat)
    return transitions


def build_flat_onset_packet(case, gap, rates, dwell_pulses, support, attack_gain, *, entry_weights=None):
    """Build time-inhomogeneous ordered-dwell HMM packet with exact uniform onset prior over `support`."""
    pulse = case.pulse
    begin, end = gap
    offsets = [0]
    labels = [f"Initial · {rates[0]:g} BPM"]
    for index, (bpm, length) in enumerate(zip(rates[1:-1], dwell_pulses, strict=True), 1):
        labels.extend(f"Stage {index} · {bpm:g} BPM · {i + 1}/{length}" for i in range(length))
        offsets.append(offsets[-1] + length)
    labels.append(f"Final · {rates[-1]:g} BPM")
    cuts = [2 * (offset + 1) for offset in offsets]
    final = cuts[-1]
    size = final + 2
    transitions = _build_flat_transitions(pulse.size, size, final, cuts, support)

    support_set = set(support)
    ratio = case.notes.steps // pulse.steps
    rows = []
    for t in range(pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1.0 + attack_gain * visible.count(1) / max(1, len(visible))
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
            row[3] = 0.0
        elif entry_weights is not None:
            row[3] *= entry_weights[t]
        peak = max(row)
        rows.append([val * (1.8 / peak) for val in row] if peak > 1.8 else row)

    packet = {
        "prior": [1.0] + [0.0] * (size - 1),
        "transitions": transitions,
        "likelihoods": rows,
    }
    return packet, offsets, labels, cuts


@dataclass
class FlatStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    offsets: list
    stage_labels: list
    cut_states: list
    candidate_starts: list
    four_bar_starts: list
    eight_bar_starts: list
    supported_starts: list
    entry_rules: list
    level: str
    fallback_reason: str | None
    diagnostics: dict


def prepare_flat_contextual_stage(
    case, cue, flat_spec, *, excerpt_start_tick, active_families=FEATURE_FAMILIES, attack_gain=0.18,
    use_contextual=True,
):
    """Exact flat onset prior over surviving eight-bar starts, with optional symbolic contextual weighting."""
    steps = case.pulse.steps
    ppq = case.score.ppq
    dwell_pulses = [int(length * steps) for length in cue.dwell_quarters]
    total_dwell = sum(dwell_pulses)
    gap = _locate_gap(case, cue.rates_bpm, total_dwell, 2)
    begin, end = gap
    candidates = list(range(begin, end - total_dwell))

    q_s, _, _ = _compatible_starts(candidates, steps, Fraction(1), cue.quarter_phase, excerpt_start_tick, ppq)
    b_s, _, _ = _compatible_starts(q_s, steps, cue.bar_length, cue.bar_phase, excerpt_start_tick, ppq)
    c_s, _, _ = _compatible_starts(b_s, steps, 2 * cue.bar_length, cue.two_bar_phase, excerpt_start_tick, ppq)
    f_s, _, _ = _compatible_starts(c_s, steps, 4 * cue.bar_length, cue.four_bar_phase, excerpt_start_tick, ppq)
    e_s, _, ok8 = _compatible_starts(f_s, steps, 8 * cue.bar_length, cue.eight_bar_phase, excerpt_start_tick, ppq)
    support = e_s if (ok8 and e_s) else f_s

    entry_weights = None
    diag = {"active_families": list(active_families) if use_contextual else [], "log_odds_by_tick": {}}
    if use_contextual and active_families:
        w = int(flat_spec["window_pulses"])
        raw = extract_symbolic_features(case, support, window_pulses=w)
        z = {fam: _standardize(raw[fam]) for fam in FEATURE_FAMILIES}
        weights = {fam: float(flat_spec[f"{fam}_weight"]) for fam in FEATURE_FAMILIES}
        cap = float(flat_spec["max_log_odds"])
        entry_weights = {}
        for t in support:
            score = sum(weights[fam] * z[fam][t] for fam in active_families)
            clipped = max(-cap, min(cap, score))
            entry_weights[t] = math.exp(clipped)
            diag["log_odds_by_tick"][str(case.pulse.tick(t))] = clipped
        diag["z_features_by_tick"] = {
            fam: {str(case.pulse.tick(t)): v for t, v in sorted(d.items())}
            for fam, d in sorted(z.items())
        }

    packet, offsets, labels, cuts = build_flat_onset_packet(
        case, gap, cue.rates_bpm, dwell_pulses, support, attack_gain, entry_weights=entry_weights
    )
    rules = []
    for t in range(case.pulse.size):
        if t not in support:
            rules.append("Zeroed by flat eight-bar onset hazard schedule (A_t[3,0]=0)")
        elif entry_weights is not None:
            rules.append(f"Flat prior 1/{len(support)} * exp({diag['log_odds_by_tick'][str(case.pulse.tick(t))]:+.3f})")
        else:
            rules.append(f"Flat uniform onset prior 1/{len(support)} (no symbolic weighting)")

    return FlatStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm, offsets=offsets,
        stage_labels=labels, cut_states=cuts, candidate_starts=candidates,
        four_bar_starts=f_s, eight_bar_starts=e_s, supported_starts=support,
        entry_rules=rules, level="flat_contextual" if use_contextual else "flat_eight_bar",
        fallback_reason=None, diagnostics=diag,
    )


def prepare_flat_soft_alignment_stage(
    case, cue, soft_spec, *, excerpt_start_tick, origin_shift_pulses=0, override_meter=None, attack_gain=0.18,
):
    """Exact flat onset prior across all bracket candidates with conservative soft alignment kernel."""
    steps = case.pulse.steps
    ppq = case.score.ppq
    dwell_pulses = [int(length * steps) for length in cue.dwell_quarters]
    total_dwell = sum(dwell_pulses)
    gap = _locate_gap(case, cue.rates_bpm, total_dwell, 2, require_same_meter=False)
    begin, end = gap
    candidates = list(range(begin, end - total_dwell))

    shifted_origin_ticks = excerpt_start_tick + origin_shift_pulses * (ppq // steps)
    local8 = (cue.eight_bar_phase - Fraction(shifted_origin_ticks, ppq)) % (8 * cue.bar_length)
    period_pulses = float(8 * cue.bar_length * steps)
    target_phase = float(local8 * steps)

    meter = case.meter
    expected_meter = cue.meter if override_meter is None else tuple(override_meter)
    meter_witnessed = all(
        meter["visible"][i] and tuple(meter["truth"][i]) == expected_meter
        for i in (begin - 2, begin - 1, end)
    )
    bracket_meter_stable = all(
        not meter["visible"][i] or tuple(meter["truth"][i]) == expected_meter
        for i in range(begin, end + 1)
    )
    meter_valid = meter_witnessed and bracket_meter_stable

    sigma = float(soft_spec["sigma_pulses"])
    floor_mass = float(soft_spec["floor_mass"])
    fallback_reason = None
    entry_weights = None
    if not meter_valid:
        fallback_reason = "meter_change_or_mismatch_uniform_fallback"
    else:
        entry_weights = {}
        for t in candidates:
            dist = _circular_distance(float(t % period_pulses), target_phase, period_pulses)
            entry_weights[t] = floor_mass + (1.0 - floor_mass) * math.exp(-0.5 * (dist / sigma) ** 2)

    packet, offsets, labels, cuts = build_flat_onset_packet(
        case, gap, cue.rates_bpm, dwell_pulses, candidates, attack_gain, entry_weights=entry_weights
    )
    rules = []
    for t in range(case.pulse.size):
        if t not in candidates:
            rules.append("Outside masked onset bracket")
        elif fallback_reason:
            rules.append(f"Flat uniform fallback: {fallback_reason}")
        else:
            rules.append(f"Flat prior 1/{len(candidates)} * soft kernel {entry_weights[t]:.4f} (sigma={sigma}, floor={floor_mass})")

    return FlatStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm, offsets=offsets,
        stage_labels=labels, cut_states=cuts, candidate_starts=candidates,
        four_bar_starts=candidates, eight_bar_starts=candidates, supported_starts=candidates,
        entry_rules=rules, level="flat_soft_eight_bar", fallback_reason=fallback_reason,
        diagnostics={"origin_shift_pulses": origin_shift_pulses, "meter_valid": meter_valid},
    )


def summarize_flat_result(stage, posterior, reference_cuts):
    """Audit inhomogeneous posterior and return onset/cut errors, entropy, and representative matrix trace."""
    err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    cdf = [sum(row[2:]) for row in posterior]
    onset = next((t for t in stage.supported_starts if cdf[t] >= 0.5), stage.supported_starts[-1])
    cut_frames = [onset + off for off in stage.offsets]
    pulse = stage.case.pulse
    cut_ticks = [pulse.tick(t) for t in cut_frames]
    cut_errors = [pred - ref for pred, ref in zip(cut_ticks, reference_cuts, strict=True)]
    probs = onset_distribution(posterior, entry_state=3, supported_starts=stage.supported_starts)
    probs_by_tick = {str(pulse.tick(t)): probs[t] for t in sorted(probs)}
    top_mass = max(probs.values()) if probs else 0.0
    ent = entropy_bits(list(probs.values()))
    # Representative transition matrix (first supported start) for 2D heatmap compatibility
    rep_t = max(1, stage.supported_starts[0])
    rep_trans = stage.packet["transitions"][rep_t - 1] if "transitions" in stage.packet else stage.packet["transition"]
    rows = [[x / 2.0 for x in r] for r in stage.packet["likelihoods"]]
    regimes = ["steady", "change"]
    begin, end = stage.gap
    trace = {
        "ticks": [pulse.tick(i) for i in range(pulse.size)],
        "transition": rep_trans,
        "emission": [[r, [1.0 - p for p in r]] for r in rows],
        "posterior": [[r[::2], r[1::2]] for r in posterior],
        "rate_labels": stage.stage_labels,
        "state_labels": [f"{label} · {reg}" for label in stage.stage_labels for reg in regimes],
        "regimes": regimes,
        "change_probability": [sum(r[1::2]) for r in posterior],
        "score_rate_order": list(stage.rates),
        "score_rate_gap": [pulse.tick(begin), pulse.tick(end)],
        "score_excursion_quarters": stage.offsets[-1] / pulse.steps,
        "entry_rule_by_pulse": stage.entry_rules,
        "supported_starts": stage.supported_starts,
        "abstention_summary": {
            "structural_abstained": len(stage.supported_starts) >= 2,
            "confidence_abstained": top_mass < 0.85,
            "abstained": len(stage.supported_starts) >= 2 or top_mass < 0.85,
            "surviving_mode_count": len(stage.supported_starts),
            "top_mode_mass": top_mass,
            "onset_entropy_bits": ent,
            "mode_masses_by_tick": probs_by_tick,
            "confidence_threshold": 0.85,
            "chosen_onset_tick": cut_ticks[0],
            "fallback_reason": stage.fallback_reason,
        },
        "summary": f"Exact flat-prior time-inhomogeneous RxInfer chain ({stage.level}); representative transition shown at first supported start.",
    }
    return {
        "level": stage.level,
        "cut_ticks": cut_ticks,
        "cut_errors_ticks": cut_errors,
        "cut_errors_quarters": [e / stage.case.score.ppq for e in cut_errors],
        "exact": all(e == 0 for e in cut_errors),
        "native_max_error": err,
        "mode_masses_by_tick": probs_by_tick,
        "top_mode_mass": top_mass,
        "entropy_bits": ent,
        "fallback_reason": stage.fallback_reason,
        "trace": trace,
    }
