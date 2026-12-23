"""Experiment 3: Uncertain alignment, pickup omission, meter changes, and soft phase emission."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import (
    BoundaryStage, _compatible_starts, build_chain_packet,
)
from coupled_midi.tempo_gate import HERE
from run import assignments, read_sections


SOFT_CONNECTIONS = [
    "state>state", "state>rate", "dwell>state", "eight_bar_phase>state",
    "phase_distance>state", "fallback_flag>state", "state>cut",
]
SOFT_EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "kernel[t] = floor_mass + (1 - floor_mass) * exp(-0.5 * (dist[t] / sigma_pulses)^2)",
    "likelihood[t] = four_bar_likelihood[t] * (meter_valid ? kernel[t] : 1.0)",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_soft_alignment_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "soft_phase_alignment.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if (sections["GNNSection"] != ["SoftPhaseAlignmentSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != SOFT_CONNECTIONS
            or sections["Equations"] != SOFT_EQUATIONS
            or set(params) != {"eight_bar_period_bars", "sigma_pulses", "floor_mass", "entry_state_index"}):
        raise ValueError("Unsupported soft phase-alignment graph")
    return params | {"sha256": digest}


def _circular_distance(a, b, period):
    diff = abs(a - b) % period
    return min(diff, period - diff)


def prepare_soft_alignment_stage(
    case, cue, boundary_spec, soft_spec, *,
    excerpt_start_tick, origin_shift_pulses=0, override_meter=None, mode="soft",
):
    """Compare hard eight-bar zeroing vs. conservative soft kernel under alignment/meter stress."""
    seq = boundary_spec["sequence"]
    steps = case.pulse.steps
    ppq = case.score.ppq
    dwell_pulses = [int(length * steps) for length in cue.dwell_quarters]
    total_dwell = sum(dwell_pulses)

    # Locate bracket using the uncorrupted tempo anchors
    from coupled_midi.beyond_eight_bar import _locate_gap
    gap = _locate_gap(case, cue.rates_bpm, total_dwell, seq["left_anchor_count"], require_same_meter=False)
    begin, end = gap
    candidates = list(range(begin, end - total_dwell))

    # Apply controlled score-to-MIDI origin shift (in pulses) to the rebased residue
    shifted_origin_ticks = excerpt_start_tick + origin_shift_pulses * (ppq // steps)
    q_starts, _, _ = _compatible_starts(candidates, steps, Fraction(1), cue.quarter_phase, shifted_origin_ticks, ppq)
    b_starts, _, _ = _compatible_starts(q_starts, steps, cue.bar_length, cue.bar_phase, shifted_origin_ticks, ppq)
    c_starts, _, _ = _compatible_starts(b_starts, steps, 2 * cue.bar_length, cue.two_bar_phase, shifted_origin_ticks, ppq)
    f_starts, _, _ = _compatible_starts(c_starts, steps, 4 * cue.bar_length, cue.four_bar_phase, shifted_origin_ticks, ppq)
    e_starts, local8, ok8 = _compatible_starts(f_starts, steps, 8 * cue.bar_length, cue.eight_bar_phase, shifted_origin_ticks, ppq)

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
    period_pulses = float(8 * cue.bar_length * steps)
    target_phase = float(local8 * steps)

    fallback_reason = None
    entry_weights = None
    applied = False
    if not meter_valid:
        support = candidates
        fallback_reason = "meter_change_or_mismatch_uniform_fallback"
    elif mode == "hard":
        if ok8 and e_starts:
            support = e_starts
            applied = len(e_starts) < len(f_starts)
        elif ok8 and f_starts:
            support = f_starts
            fallback_reason = "hard_eight_bar_empty_fallback_to_four_bar"
        else:
            support = candidates
            fallback_reason = "hard_origin_shift_broke_four_bar_support_uniform_fallback"
    elif mode == "soft":
        # Keep ALL candidate pulses alive with Gaussian-plus-floor kernel around shifted 8-bar residue
        support = candidates
        entry_weights = {}
        for t in candidates:
            dist = _circular_distance(float(t % period_pulses), target_phase, period_pulses)
            entry_weights[t] = floor_mass + (1.0 - floor_mass) * math.exp(-0.5 * (dist / sigma) ** 2)
        applied = True
    else:
        raise ValueError(f"Unsupported alignment mode: {mode}")

    packet, offsets, labels, cuts = build_chain_packet(
        case, gap, cue.rates_bpm, dwell_pulses, support, seq, entry_weights=entry_weights
    )
    rules = []
    for t in range(case.pulse.size):
        if t not in support:
            rules.append(
                f"Zeroed by hard {mode} support (origin_shift={origin_shift_pulses:+d} pulses)"
            )
        elif entry_weights is not None:
            rules.append(
                f"Soft alignment kernel weight={entry_weights[t]:.4f} (sigma={sigma}, floor={floor_mass}, shift={origin_shift_pulses:+d})"
            )
        elif fallback_reason:
            rules.append(f"Retained uniform fallback: {fallback_reason}")
        else:
            rules.append(f"Retained hard support (shift={origin_shift_pulses:+d})")

    return BoundaryStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm, offsets=offsets,
        stage_labels=labels, cut_states=cuts, candidate_starts=candidates,
        quarter_starts=q_starts, bar_starts=b_starts, cycle_starts=c_starts,
        four_bar_starts=f_starts, eight_bar_starts=e_starts, supported_starts=support,
        entry_rules=rules, level="soft_eight_bar" if mode == "soft" else "eight_bar",
        applied=applied, meter_witnessed=meter_valid, fallback_reason=fallback_reason,
        local_eight_bar_residue=local8, eight_bar_period=8 * cue.bar_length,
        local_sixteen_bar_residue=local8, sixteen_bar_period=16 * cue.bar_length,
        model_sha256=soft_spec["sha256"],
        abstention_min_support=int(boundary_spec["abstention_min_support"]),
        abstention_confidence_threshold=float(boundary_spec["abstention_confidence_threshold"]),
    )


def inject_meter_change(case, new_meter=(2, 4)):
    """Return a deep-copied case with a visible meter change at the midpoint of the masked tempo bracket."""
    from coupled_midi.model import masked_intervals
    copy = deepcopy(case)
    intervals = list(masked_intervals(copy.tempo["visible"]))
    begin, end = intervals[0]
    mid = (begin + end) // 2
    for i in range(mid, len(copy.meter["truth"])):
        copy.meter["truth"][i] = list(new_meter)
    copy.meter["visible"][mid] = True
    return copy
