"""Experiment 1: Eight-bar boundary, surviving aliases, abstention, and negative controls."""

from dataclasses import dataclass, replace
from fractions import Fraction
import math

from coupled_midi.model import masked_intervals
from coupled_midi.offquarter_sequence import load_sequence_model
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from real_midi.score import Tempo
from run import assignments, posterior_check, read_sections


BOUNDARY_CONNECTIONS = [
    "state>state", "state>rate", "dwell>state", "eight_bar_phase>state",
    "eight_bar_period>state", "state>abstention_flag", "state>cut",
]
BOUNDARY_EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = four_bar_likelihood[t] * eight_bar_entry_support[t]",
    "abstained = (support_count >= abstention_min_support) or (top_mode_mass < abstention_confidence_threshold)",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_boundary_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "eight_bar_boundary.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if (sections["GNNSection"] != ["EightBarBoundarySequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != BOUNDARY_CONNECTIONS
            or sections["Equations"] != BOUNDARY_EQUATIONS
            or set(params) != {
                "eight_bar_period_bars", "entry_state_index",
                "abstention_min_support", "abstention_confidence_threshold",
            }):
        raise ValueError("Unsupported eight-bar boundary graph")
    return params | {"sequence": load_sequence_model(directory), "sha256": digest}


@dataclass
class BoundaryStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    offsets: list
    stage_labels: list
    cut_states: list
    candidate_starts: list
    quarter_starts: list
    bar_starts: list
    cycle_starts: list
    four_bar_starts: list
    eight_bar_starts: list
    supported_starts: list
    entry_rules: list
    level: str
    applied: bool
    meter_witnessed: bool
    fallback_reason: str | None
    local_eight_bar_residue: Fraction
    eight_bar_period: Fraction
    local_sixteen_bar_residue: Fraction
    sixteen_bar_period: Fraction
    model_sha256: str
    abstention_min_support: int
    abstention_confidence_threshold: float

    @property
    def models(self):
        return [self.packet]


def _compatible_starts(candidates, steps, period_q, residue_q, excerpt_start_tick, ppq):
    local = (residue_q - Fraction(excerpt_start_tick, ppq)) % period_q
    period_p = period_q * steps
    if period_p.denominator != 1:
        return [], local, False
    target = local * steps
    return [t for t in candidates if t % period_p == target], local, True


def _locate_gap(case, rates, total_dwell_pulses, left_anchor_count, require_same_meter=True):
    pulse = case.pulse
    tempo, meter = case.tempo, case.meter
    gaps = []
    for begin, end in masked_intervals(tempo["visible"]):
        if begin < left_anchor_count or end >= pulse.size or end - begin <= total_dwell_pulses:
            continue
        anchors = (begin - 2, begin - 1, end)
        if not all(tempo["visible"][i] and meter["visible"][i] for i in anchors):
            continue
        if require_same_meter and len({tuple(meter["truth"][i]) for i in anchors}) != 1:
            continue
        if any(abs(60_000_000 / tempo["truth"][i] - bpm) >= 0.01
               for i, bpm in zip(anchors, (rates[0], rates[0], rates[-1]), strict=True)):
            continue
        gaps.append((begin, end))
    if len(gaps) != 1:
        raise ValueError(f"Expected one masked tempo bracket matching {rates}, found {len(gaps)}")
    return gaps[0]


def build_chain_packet(case, gap, rates, dwell_pulses, support, spec_seq, *, entry_weights=None):
    """Build the ordered dwell HMM transition matrix and emission rows."""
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
    transition = [[0.0] * size for _ in range(size)]
    q = spec_seq["advance_probability"]
    for state in (0, 1):
        transition[0][state] = 1.0 - q
        transition[3][state] = q
    for state in range(2, final, 2):
        dest = state + 2
        dest += dest in cuts
        transition[dest][state] = transition[dest][state + 1] = 1.0
    transition[final][final] = transition[final][final + 1] = 1.0

    support_set = set(support)
    rows = []
    ratio = case.notes.steps // pulse.steps
    for t in range(pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1.0 + spec_seq["attack_gain"] * visible.count(1) / max(1, len(visible))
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
        rows.append(row)
    # Rescale any row whose entry exceeds 2.0 (keeps RxInfer observation factor emissions valid in [0, 1])
    scaled = []
    for row in rows:
        peak = max(row)
        scaled.append([val * (1.8 / peak) for val in row] if peak > 1.8 else row)
    packet = engine.packet([1.0] + [0.0] * (size - 1), transition, scaled)
    return packet, offsets, labels, cuts


def prepare_boundary_stage(case, cue, spec, level, *, excerpt_start_tick, override_meter=None):
    """Prepare `four_bar`, `eight_bar`, `no_cue`, `mismatched_meter`, or `sixteen_bar` stage."""
    seq = spec["sequence"]
    steps = case.pulse.steps
    dwell_pulses = [length * steps for length in cue.dwell_quarters]
    total_dwell = sum(dwell_pulses)
    if any(x.denominator != 1 for x in dwell_pulses) or total_dwell > seq["maximum_dwell_pulses"]:
        raise ValueError("Dwell must lie on the eighth-note pulse grid")
    dwell_pulses = list(map(int, dwell_pulses))
    total_dwell = int(total_dwell)
    gap = _locate_gap(case, cue.rates_bpm, total_dwell, seq["left_anchor_count"])
    begin, end = gap
    candidates = list(range(begin, end - total_dwell))
    ppq = case.score.ppq

    q_starts, _, _ = _compatible_starts(candidates, steps, Fraction(1), cue.quarter_phase, excerpt_start_tick, ppq)
    b_starts, _, _ = _compatible_starts(q_starts, steps, cue.bar_length, cue.bar_phase, excerpt_start_tick, ppq)
    c_starts, _, _ = _compatible_starts(b_starts, steps, 2 * cue.bar_length, cue.two_bar_phase, excerpt_start_tick, ppq)
    f_starts, _, _ = _compatible_starts(c_starts, steps, 4 * cue.bar_length, cue.four_bar_phase, excerpt_start_tick, ppq)
    e_starts, local8, ok8 = _compatible_starts(f_starts, steps, 8 * cue.bar_length, cue.eight_bar_phase, excerpt_start_tick, ppq)
    s_starts, local16, ok16 = _compatible_starts(e_starts, steps, 16 * cue.bar_length, cue.sixteen_bar_phase, excerpt_start_tick, ppq)

    meter = case.meter
    expected_meter = cue.meter if override_meter is None else tuple(override_meter)
    meter_witnessed = all(
        meter["visible"][i] and tuple(meter["truth"][i]) == expected_meter
        for i in (begin - 2, begin - 1, end)
    )
    # Also ensure no visible meter change exists anywhere inside the masked bracket
    bracket_meter_stable = all(
        not meter["visible"][i] or tuple(meter["truth"][i]) == expected_meter
        for i in range(begin, end + 1)
    )
    meter_valid = meter_witnessed and bracket_meter_stable

    fallback_reason = None
    applied = False
    if level in ("four_bar", "no_cue"):
        support = f_starts
        fallback_reason = "no_cue_control" if level == "no_cue" else None
    elif level in ("eight_bar", "mismatched_meter"):
        if level == "mismatched_meter":
            support = f_starts
            fallback_reason = "mismatched_meter_witness"
        elif not meter_valid:
            support = f_starts
            fallback_reason = "meter_witness_failed"
        elif not ok8 or not e_starts:
            support = f_starts
            fallback_reason = "empty_or_noninteger_eight_bar_support"
        else:
            support = e_starts
            applied = len(e_starts) < len(f_starts)
            if not applied:
                fallback_reason = "eight_bar_leaves_all_four_bar_starts"
    elif level == "sixteen_bar":
        if not meter_valid:
            support = f_starts
            fallback_reason = "meter_witness_failed"
        elif not ok16 or not s_starts:
            support = e_starts if (ok8 and e_starts) else f_starts
            fallback_reason = "empty_or_noninteger_sixteen_bar_support"
        else:
            support = s_starts
            applied = len(s_starts) < len(e_starts)
    else:
        raise ValueError(f"Unsupported boundary level: {level}")

    packet, offsets, labels, cuts = build_chain_packet(case, gap, cue.rates_bpm, dwell_pulses, support, seq)

    # Explain every candidate pulse's entry support rule explicitly
    f_set, e_set, s_set = set(f_starts), set(e_starts), set(s_starts)
    rules = []
    for t in range(case.pulse.size):
        if t < begin or t >= end - total_dwell:
            rules.append("Outside masked onset bracket (entry_state=0)")
        elif t not in f_set:
            rules.append("Zeroed by inherited four-bar phase support")
        elif level in ("four_bar", "no_cue"):
            rules.append("Retained under four-bar support (no eight-bar cue)")
        elif level == "mismatched_meter" or not meter_valid:
            rules.append("Retained: explicit fallback to four-bar support on meter mismatch")
        elif level == "eight_bar":
            if t in e_set:
                rules.append("Retained under eight-bar support (compatible residue)")
            else:
                rules.append("Zeroed by eight-bar entry support (incompatible 4-bar alias)")
        elif level == "sixteen_bar":
            if t in s_set:
                rules.append("Retained under sixteen-bar score-info control")
            elif t in e_set:
                rules.append("Zeroed by sixteen-bar score-info control (8-bar alias eliminated)")
            else:
                rules.append("Zeroed by eight-bar entry support (incompatible 4-bar alias)")

    return BoundaryStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm, offsets=offsets,
        stage_labels=labels, cut_states=cuts, candidate_starts=candidates,
        quarter_starts=q_starts, bar_starts=b_starts, cycle_starts=c_starts,
        four_bar_starts=f_starts, eight_bar_starts=e_starts, supported_starts=support,
        entry_rules=rules, level=level, applied=applied, meter_witnessed=meter_valid,
        fallback_reason=fallback_reason, local_eight_bar_residue=local8,
        eight_bar_period=8 * cue.bar_length, local_sixteen_bar_residue=local16,
        sixteen_bar_period=16 * cue.bar_length, model_sha256=spec["sha256"],
        abstention_min_support=int(spec["abstention_min_support"]),
        abstention_confidence_threshold=float(spec["abstention_confidence_threshold"]),
    )


def onset_distribution(posterior, entry_state=3, supported_starts=None):
    """Exact marginal probability of first onset at each pulse t."""
    raw = [row[entry_state] for row in posterior]
    total = sum(raw)
    if total <= 0:
        return [0.0] * len(raw)
    dist = [v / total for v in raw]
    if supported_starts is not None:
        return {t: dist[t] for t in supported_starts}
    return dist


def entropy_bits(probs):
    return -sum(p * math.log2(p) for p in probs if p > 0.0)


def finish_boundary_stage(stage, results, observed, before, detail, reference_cuts=None):
    if len(results) != 1:
        raise ValueError("Expected one exact native posterior")
    posterior = results[0]["posterior"]
    error = posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    cdf = [sum(row[2:]) for row in posterior]
    onset = next((t for t in stage.supported_starts if cdf[t] >= 0.5), stage.supported_starts[-1])
    cut_frames = [onset + offset for offset in stage.offsets]
    pulse = stage.case.pulse
    begin, end = stage.gap
    cuts = [pulse.tick(t) for t in cut_frames]
    lo, hi = pulse.tick(begin), pulse.tick(end)
    tempomap = {event.tick: event.us_per_quarter for event in before.tempos if not lo <= event.tick < hi}
    for tick, bpm in zip(cuts[:-1], stage.rates[1:-1], strict=True):
        tempomap[tick] = round(60_000_000 / bpm)
    tempomap[cuts[-1]] = stage.case.tempo["truth"][end]
    events = []
    for tick, rate in sorted(tempomap.items()):
        if not events or events[-1].us_per_quarter != rate:
            events.append(Tempo(tick, rate))
    result = replace(before, tempos=tuple(events))

    mode_probs = onset_distribution(posterior, entry_state=stage.cut_states[0] + 1, supported_starts=stage.supported_starts)
    mode_ticks = {str(pulse.tick(t)): p for t, p in mode_probs.items()}
    top_mode_mass = max(mode_probs.values()) if mode_probs else 0.0
    structural_abstention = len(stage.supported_starts) >= stage.abstention_min_support
    confidence_abstention = top_mode_mass < stage.abstention_confidence_threshold
    ent = entropy_bits(list(mode_probs.values()))

    rows = [[x / 2 for x in row] for row in stage.packet["likelihoods"]]
    regimes = ["steady", "change"]
    abstention = {
        "structural_abstained": structural_abstention,
        "confidence_abstained": confidence_abstention,
        "abstained": structural_abstention or confidence_abstention,
        "surviving_mode_count": len(stage.supported_starts),
        "top_mode_mass": top_mode_mass,
        "onset_entropy_bits": ent,
        "mode_masses_by_tick": mode_ticks,
        "confidence_threshold": stage.abstention_confidence_threshold,
        "chosen_onset_tick": cuts[0],
        "fallback_reason": stage.fallback_reason,
    }
    trace = detail["matrix_trace"] | {
        "transition": stage.packet["transition"],
        "emission": [[row, [1.0 - p for p in row]] for row in rows],
        "posterior": [[row[::2], row[1::2]] for row in posterior],
        "rate_labels": stage.stage_labels,
        "state_labels": [f"{label} · {regime}" for label in stage.stage_labels for regime in regimes],
        "regimes": regimes,
        "change_probability": [sum(row[1::2]) for row in posterior],
        "score_rate_order": list(stage.rates),
        "score_rate_gap": [lo, hi],
        "score_excursion_quarters": stage.offsets[-1] / pulse.steps,
        "entry_rule_by_pulse": stage.entry_rules,
        "abstention_summary": abstention,
        "four_bar_starts": stage.four_bar_starts,
        "eight_bar_starts": stage.eight_bar_starts,
        "supported_starts": stage.supported_starts,
    }
    if stage.level in ("eight_bar", "sixteen_bar") and stage.meter_witnessed:
        trace["score_eight_bar_phase_quarters"] = float(stage.local_eight_bar_residue)
        trace["score_eight_bar_length_quarters"] = float(stage.eight_bar_period)
    if stage.level == "sixteen_bar" and stage.applied:
        trace["score_sixteen_bar_phase_quarters"] = float(stage.local_sixteen_bar_residue)
        trace["score_sixteen_bar_length_quarters"] = float(stage.sixteen_bar_period)
        trace["summary"] = "Sixteen-bar score-information control adds one extra publisher coordinate bit."
    elif stage.level == "eight_bar":
        trace["summary"] = (
            "Multiple starts eight bars apart remain compatible; choice and abstention are reported separately."
            if structural_abstention
            else "Eight-bar support narrows four-bar aliases to a single compatible start."
        )
    elif stage.level == "mismatched_meter":
        trace["summary"] = "Mismatched meter witness triggers explicit fallback to four-bar support."
    elif stage.level == "no_cue":
        trace["summary"] = "No-cue negative control reproduces the four-bar baseline packet identically."

    cut_errors = None
    if reference_cuts is not None:
        cut_errors = [pred - ref for pred, ref in zip(cuts, reference_cuts, strict=True)]

    sequence = {
        "level": stage.level,
        "cut_ticks": cuts,
        "cut_frames": cut_frames,
        "cut_errors_ticks": cut_errors,
        "rates_bpm": list(stage.rates),
        "cut_state_starts": stage.cut_states,
        "runs": [[begin, end]],
        "candidate_starts": stage.candidate_starts,
        "quarter_starts": stage.quarter_starts,
        "bar_starts": stage.bar_starts,
        "cycle_starts": stage.cycle_starts,
        "four_bar_starts": stage.four_bar_starts,
        "eight_bar_starts": stage.eight_bar_starts,
        "supported_starts": stage.supported_starts,
        "applied": stage.applied,
        "meter_witnessed": stage.meter_witnessed,
        "fallback_reason": stage.fallback_reason,
        "native_max_error": error,
        "onset_cdf": cdf,
        "abstention": abstention,
    }
    return observed, result, detail | {
        "tempo": detail["tempo"] | {
            "recovered": [e.us_per_quarter for e in engine.clock_series(events, pulse)],
            "recovered_events": [[e.tick, e.us_per_quarter] for e in events],
        },
        "sequence": sequence,
        "matrix_trace": trace,
        "native_max_error": max(error, detail["native_max_error"]),
    }
