"""2x2 calibrated uncertain-dwell branching HMM (onset prior x metric dwell prior + symbolic exit cues)."""

from dataclasses import dataclass
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import _locate_gap, entropy_bits
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, _standardize, extract_symbolic_features,
)
from coupled_midi.flat_prior import inhomogeneous_posterior_check
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from run import assignments, read_sections


def load_calibrated_dwell_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "calibrated_dwell.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if sections["GNNSection"] != ["CalibratedDwellTempoSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]:
        raise ValueError("Unsupported calibrated dwell graph")
    return params | {"sha256": digest}


def _metric_dwell_prior(candidate_dwells_quarters, bar_length_quarters, spec):
    """Declared metric-aligned prior: whole-bar > half-bar > quarter > sub-quarter (no truth peeking)."""
    bar_q = float(bar_length_quarters)
    weights = []
    for dq in candidate_dwells_quarters:
        if bar_q > 0 and abs((dq / bar_q) - round(dq / bar_q)) < 1e-9:
            w = float(spec["bar_multiple_bonus"])
        elif bar_q > 0 and abs((dq / (bar_q / 2)) - round(dq / (bar_q / 2))) < 1e-9:
            w = float(spec["half_bar_bonus"])
        elif abs(dq - round(dq)) < 1e-9:
            w = float(spec["quarter_bonus"])
        else:
            w = 1.0
        weights.append(w)
    total = sum(weights)
    return [w / total for w in weights]


@dataclass
class CalibratedDwellStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    candidate_dwells_pulses: list
    branch_entry_states: list
    final_state: int
    stage_labels: list
    supported_starts: list
    dwell_prior: list
    mode_name: str
    eight_bar_applied: bool


def prepare_calibrated_dwell_stage(
    case, cue, spec, candidate_dwells_quarters, *,
    excerpt_start_tick, onset_prior_mode, dwell_prior_mode, use_symbolic_exit,
    mode_name, override_gap=None,
):
    """Build exact branching dwell HMM under homogeneous geometric or flat telescoping onset hazard."""
    steps = case.pulse.steps
    dwells_p = []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        if fp.denominator != 1 or fp <= 0:
            raise ValueError(f"Candidate dwell {dq}q is not a positive integer number of pulses")
        dwells_p.append(int(fp))
    min_d = min(dwells_p)
    gap = override_gap if override_gap is not None else _locate_gap(case, cue.rates_bpm, min_d, 2)
    begin, end = gap
    candidates = list(range(begin, end - min_d))

    # Optional eight-bar onset support
    local8 = (cue.eight_bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % (8 * cue.bar_length)
    period8 = 8 * cue.bar_length * steps
    if period8.denominator == 1:
        comp = [t for t in candidates if t % period8 == local8 * steps]
        supported = comp if 0 < len(comp) < len(candidates) else candidates
        eight_applied = 0 < len(comp) < len(candidates)
    else:
        supported = candidates
        eight_applied = False

    if dwell_prior_mode == "uniform":
        prior_weights = [1.0 / len(dwells_p)] * len(dwells_p)
    elif dwell_prior_mode == "metric":
        prior_weights = _metric_dwell_prior(candidate_dwells_quarters, cue.bar_length, spec)
    else:
        raise ValueError(f"Unsupported dwell_prior_mode: {dwell_prior_mode}")

    # State layout: (0,1)=initial, each branch b has 2*d_b states, (final, final+1)=final
    branch_entries = []
    branch_ranges = []
    labels = [f"Initial · {cue.rates_bpm[0]:g} BPM"]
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

    # Build deterministic branch progression matrix
    base = [[0.0] * size for _ in range(size)]
    for (start, _), d in zip(branch_ranges, dwells_p, strict=True):
        for s_idx in range(d):
            steady = start + 2 * s_idx
            change = steady + 1
            dest = start + 2 * (s_idx + 1) if s_idx + 1 < d else final + 1
            base[dest][steady] = base[dest][change] = 1.0
    base[final][final] = base[final][final + 1] = 1.0

    # Emissions: optional visible symbolic exit-boundary likelihood on shared exit state `final + 1`
    exit_weights = None
    exit_candidates = list(range(begin + min_d, end))
    if use_symbolic_exit and len(exit_candidates) >= 2:
        w = int(spec["window_pulses"])
        raw = extract_symbolic_features(case, exit_candidates, window_pulses=w)
        z = {fam: _standardize(raw[fam]) for fam in FEATURE_FAMILIES}
        f_w = {fam: float(spec[f"exit_{fam}_weight"]) for fam in FEATURE_FAMILIES}
        cap = float(spec["max_log_odds"])
        exit_weights = {}
        for t in exit_candidates:
            score = sum(f_w[fam] * z[fam][t] for fam in FEATURE_FAMILIES)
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
        row = [(attack if st % 2 else 1.0) if st in allowed else 0.0 for st in range(size)]
        if t not in support_set:
            for e in entry_set:
                row[e] = 0.0
        if exit_weights is not None and t in exit_weights:
            row[final + 1] *= exit_weights[t]
        peak = max(row)
        rows.append([val * (1.8 / peak) for val in row] if peak > 1.8 else row)

    if onset_prior_mode == "geometric":
        q = float(spec["advance_probability"])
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


def summarize_calibrated_dwell(stage, posterior, reference_cuts):
    err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    steps = stage.case.pulse.steps
    ppq = stage.case.score.ppq
    branch_masses = [sum(row[e] for row in posterior) for e in stage.branch_entry_states]
    tot = sum(branch_masses)
    dwell_post = {
        f"{d / steps:g}": m / tot
        for d, m in zip(stage.candidate_dwells_pulses, branch_masses, strict=True)
    }
    ent = entropy_bits(list(dwell_post.values()))
    map_idx = max(range(len(branch_masses)), key=lambda i: branch_masses[i])
    map_d_q = stage.candidate_dwells_pulses[map_idx] / steps
    exp_d_q = sum((d / steps) * (m / tot) for d, m in zip(stage.candidate_dwells_pulses, branch_masses, strict=True))

    onset_mass = [sum(row[e] for e in stage.branch_entry_states) for row in posterior]
    om_tot = sum(onset_mass)
    o_cdf, acc = [], 0.0
    for m in onset_mass:
        acc += m / om_tot
        o_cdf.append(acc)
    onset_f = next((t for t in stage.supported_starts if o_cdf[t] >= 0.5), stage.supported_starts[-1])

    exit_mass = [row[stage.final_state + 1] for row in posterior]
    em_tot = sum(exit_mass)
    e_cdf, acc = [], 0.0
    for m in exit_mass:
        acc += (m / em_tot) if em_tot > 0 else 0.0
        e_cdf.append(acc)
    exit_f = next((t for t in range(len(e_cdf)) if e_cdf[t] >= 0.5), min(stage.gap[1] - 1, onset_f + stage.candidate_dwells_pulses[map_idx]))

    pulse = stage.case.pulse
    cuts = [pulse.tick(onset_f), pulse.tick(exit_f)]
    cut_errs = [p - r for p, r in zip(cuts, reference_cuts, strict=True)]
    return {
        "mode": stage.mode_name,
        "dwell_posterior": dwell_post,
        "dwell_entropy_bits": ent,
        "map_dwell_quarters": map_d_q,
        "expected_dwell_quarters": exp_d_q,
        "cut_ticks": cuts,
        "cut_errors_quarters": [e / ppq for e in cut_errs],
        "exact": all(e == 0 for e in cut_errs),
        "native_max_error": err,
    }
