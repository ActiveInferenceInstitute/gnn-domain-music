"""Long-dwell duration-run-length semi-Markov compression for ordered tempo cuts."""

from dataclasses import dataclass
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import (
    _compatible_starts, _locate_gap, entropy_bits,
)
from coupled_midi.flat_prior import inhomogeneous_posterior_check
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from run import assignments, read_sections


def load_long_dwell_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "long_dwell_compressed.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {"attack_gain", "max_support_onsets", "compression", "entry_state_index"}
    if (sections["GNNSection"] != ["LongDwellCompressedSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or params["compression"] != "duration_run_length_sparse_hazard"
            or params["entry_state_index"] != 0
            or not 0 <= params["attack_gain"] <= 1
            or not 1 <= params["max_support_onsets"] <= 8):
        raise ValueError("Unsupported long-dwell compressed graph")
    return params | {"sha256": digest}


@dataclass
class LongDwellStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    dwell_pulses: tuple
    offsets: list
    supported_starts: list
    onset_segment_states: dict
    state_labels: list
    state_count: int
    expanded_state_count: int
    level: str
    fallback_reason: str | None

    @property
    def models(self):
        return [self.packet]


def prepare_long_dwell_stage(case, cue, spec, *, excerpt_start_tick, onset_prior_mode="flat"):
    """Build compressed run-length HMM for fixed published dwells of any length."""
    steps = case.pulse.steps
    ppq = case.score.ppq
    dwell_pulses = []
    for length in cue.dwell_quarters:
        value = Fraction(str(length)) * steps
        if value.denominator != 1 or value <= 0:
            raise ValueError("Published dwell must lie on the pulse grid")
        dwell_pulses.append(int(value))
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
        support = candidates[:1]
    if len(support) > int(spec["max_support_onsets"]):
        raise ValueError(
            f"Support has {len(support)} onsets, exceeds max_support_onsets={spec['max_support_onsets']}"
        )

    # Ordered stage run starts: segment 0 is rate[1], ..., last segment is final rate.
    offsets = [0]
    for pulse in dwell_pulses:
        offsets.append(offsets[-1] + pulse)
    stage_runs = len(offsets)  # = len(rates) - 1 segments per onset
    if stage_runs != len(cue.rates_bpm) - 1:
        raise ValueError("Ordered segment count must equal len(rates) - 1")
    size = 1 + len(support) * stage_runs
    expanded = 2 * total_dwell + 4

    onset_segment_states = {}
    labels = ["Initial"]
    cursor = 1
    for t0 in support:
        states = []
        for j in range(stage_runs):
            states.append(cursor)
            rate_label = float(cue.rates_bpm[1 + j])
            labels.append(f"onset@{case.pulse.tick(t0)} · run{j} · seg_start={case.pulse.tick(t0 + offsets[j])} · {rate_label:g} BPM")
            cursor += 1
        onset_segment_states[t0] = states

    n = case.pulse.size
    support_set = set(support)
    remaining = {t0: len(support) - i for i, t0 in enumerate(sorted(support))}
    transitions = []
    for t in range(1, n):
        # Start with deterministic self-loops on every column.
        mat = [[0.0] * size for _ in range(size)]
        for col in range(size):
            mat[col][col] = 1.0
        # Initial state hazard / stay
        if t in support_set:
            h = 1.0 / remaining[t]
            mat[0][0] = 1.0 - h
            mat[onset_segment_states[t][0]][0] = h
        else:
            mat[0][0] = 1.0
        # Scheduled sparse run-length transitions for each admissible onset
        for t0 in support:
            states = onset_segment_states[t0]
            for j in range(stage_runs - 1):
                switch_frame = t0 + offsets[j + 1]
                if t == switch_frame:
                    mat[states[j]][states[j]] = 0.0
                    mat[states[j + 1]][states[j]] = 1.0
        for col in range(size):
            total = sum(mat[row][col] for row in range(size))
            if abs(total - 1.0) > 1e-12:
                raise ValueError(f"Compressed transition column {col} at t={t} sums to {total}")
        transitions.append(mat)

    # Emissions: bracket support, plus attack factor only on scheduled cut frames.
    ratio = case.notes.steps // steps
    rows = []
    attack_gain = float(spec["attack_gain"])
    final_states = {t0: onset_segment_states[t0][-1] for t0 in support}
    cut_frame_state = {}
    for t0 in support:
        for j, state in enumerate(onset_segment_states[t0]):
            cut_frame_state[(t0 + offsets[j], state)] = True
    for t in range(n):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1.0 + attack_gain * visible.count(1) / max(1, len(visible))
        if t < begin:
            allowed = {0}
        elif t >= end:
            allowed = set(final_states.values())
        elif t == end - 1:
            allowed = set(final_states.values())
        else:
            allowed = None  # all states
        row = [0.0] * size
        for state in range(size):
            if allowed is not None and state not in allowed:
                continue
            if state != 0 and (t, state) in cut_frame_state:
                row[state] = attack
            else:
                row[state] = 1.0
        peak = max(row)
        rows.append([value * (1.8 / peak) for value in row] if peak > 1.8 else row)

    prior = [1.0] + [0.0] * (size - 1)
    if onset_prior_mode == "flat":
        packet = {"prior": prior, "transitions": transitions, "likelihoods": rows}
    elif onset_prior_mode == "geometric":
        q = 0.14
        mat = [[0.0] * size for _ in range(size)]
        for col in range(size):
            mat[col][col] = 1.0
        mat[0][0] = 1.0 - q
        for t0 in support:
            mat[onset_segment_states[t0][0]][0] = q / len(support)
        for t0 in support:
            states = onset_segment_states[t0]
            for j in range(stage_runs - 1):
                mat[states[j]][states[j]] = 0.0
                mat[states[j + 1]][states[j]] = 1.0
        packet = {"prior": prior, "transition": mat, "likelihoods": rows}
    else:
        raise ValueError(f"Unsupported onset_prior_mode: {onset_prior_mode}")

    return LongDwellStage(
        case=case, packet=packet, gap=gap,
        rates=tuple(float(x) for x in cue.rates_bpm),
        dwell_pulses=tuple(dwell_pulses), offsets=offsets,
        supported_starts=support, onset_segment_states=onset_segment_states,
        state_labels=labels, state_count=size, expanded_state_count=expanded,
        level="long_dwell_compressed", fallback_reason=None,
    )


def onset_probabilities(stage, posterior):
    """Exact marginal probability of onset at each supported start pulse."""
    probs = {}
    for t0 in stage.supported_starts:
        entry = stage.onset_segment_states[t0][0]
        probs[t0] = posterior[t0][entry]
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("Zero posterior mass across supported onsets")
    return {t: p / total for t, p in probs.items()}


def summarize_long_dwell(stage, posterior, reference_cuts):
    err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    pulse = stage.case.pulse
    ppq = stage.case.score.ppq
    probs = onset_probabilities(stage, posterior)
    cdf, acc = {}, 0.0
    for t0 in stage.supported_starts:
        acc += probs[t0]
        cdf[t0] = acc
    onset = next((t0 for t0 in stage.supported_starts if cdf[t0] >= 0.5), stage.supported_starts[-1])
    cut_frames = [onset + offset for offset in stage.offsets]
    cut_ticks = [pulse.tick(frame) for frame in cut_frames]
    errors = [pred - ref for pred, ref in zip(cut_ticks, reference_cuts, strict=True)]
    probs_by_tick = {str(pulse.tick(t0)): p for t0, p in sorted(probs.items())}
    top = max(probs.values())
    true_tick = str(reference_cuts[0])
    return {
        "level": stage.level,
        "onset_prior_mode": "flat" if "transitions" in stage.packet else "geometric",
        "state_count": stage.state_count,
        "expanded_state_count": stage.expanded_state_count,
        "compression_ratio": stage.expanded_state_count / stage.state_count,
        "n_pulses": pulse.size,
        "support_ticks": [pulse.tick(t0) for t0 in stage.supported_starts],
        "cut_ticks": cut_ticks,
        "cut_errors_ticks": errors,
        "cut_errors_quarters": [e / ppq for e in errors],
        "exact": all(e == 0 for e in errors),
        "prob_true_onset": probs_by_tick.get(true_tick, 0.0),
        "prob_by_onset_tick": probs_by_tick,
        "top_mode_mass": top,
        "entropy_bits": entropy_bits(list(probs.values())),
        "native_max_error": err,
    }
