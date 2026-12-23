"""Experiment 5: Uncertain intermediate dwell branching HMM vs. fixed-dwell decoding."""

from dataclasses import dataclass, replace
from fractions import Fraction

from coupled_midi.beyond_eight_bar import _locate_gap, entropy_bits
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from real_midi.score import Tempo
from run import assignments, posterior_check, read_sections


DWELL_CONNECTIONS = [
    "state>state", "state>rate", "dwell_branch>state", "state>onset", "state>exit",
]
DWELL_EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], branching_dwell_transition)",
    "likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * entry_support[t]",
    "dwell_posterior[b] = sum_t(P(entry_change_b[t]))",
    "onset = first_posterior_median(onset_cdf)",
    "exit = first_posterior_median(exit_cdf)",
]


def load_uncertain_dwell_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "uncertain_dwell.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if (sections["GNNSection"] != ["UncertainDwellTempoSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != DWELL_CONNECTIONS
            or sections["Equations"] != DWELL_EQUATIONS
            or set(params) != {"advance_probability", "attack_gain", "max_branch_count", "dwell_prior_shape"}):
        raise ValueError("Unsupported uncertain-dwell graph")
    return params | {"sha256": digest}


@dataclass
class UncertainDwellStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    candidate_dwells_pulses: list
    branch_entry_states: list
    branch_state_ranges: list
    final_state: int
    stage_labels: list
    supported_starts: list
    dwell_prior: list
    model_sha256: str
    eight_bar_applied: bool

    @property
    def models(self):
        return [self.packet]


def prepare_uncertain_dwell_stage(
    case, cue, spec, candidate_dwells_quarters, *,
    excerpt_start_tick=0, use_eight_bar=True, override_gap=None,
):
    """Build an exact column-stochastic branching dwell HMM over candidate intermediate durations."""
    if len(cue.rates_bpm) != 3:
        raise ValueError("Uncertain-dwell branching chain requires a 3-rate ordered excursion (r0, r1, r2)")
    steps = case.pulse.steps
    dwells_p = []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        if fp.denominator != 1 or fp <= 0:
            raise ValueError(f"Candidate dwell {dq}q is not a positive integer number of pulses")
        dwells_p.append(int(fp))
    if len(dwells_p) > int(spec["max_branch_count"]) or len(set(dwells_p)) != len(dwells_p):
        raise ValueError("Candidate dwells must be unique and within max_branch_count")

    max_d = max(dwells_p)
    min_d = min(dwells_p)
    gap = override_gap if override_gap is not None else _locate_gap(case, cue.rates_bpm, min_d, 2)
    begin, end = gap
    if end - begin <= min_d:
        raise ValueError("Masked bracket is too narrow for the smallest candidate dwell")

    # Optional eight-bar onset support
    candidates = list(range(begin, end - min_d))
    supported = candidates
    eight_applied = False
    if use_eight_bar:
        local8 = (cue.eight_bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % (8 * cue.bar_length)
        period8 = 8 * cue.bar_length * steps
        if period8.denominator == 1:
            comp = [t for t in candidates if t % period8 == local8 * steps]
            if 0 < len(comp) < len(candidates):
                supported = comp
                eight_applied = True

    # Layout state space:
    # 0, 1: initial (steady, change)
    # For each branch b with dwell d_b: d_b pairs (steady, change) = 2 * d_b states
    # Final (steady, change): 2 states
    branch_entries = []
    branch_ranges = []
    labels = [f"Initial · {cue.rates_bpm[0]:g} BPM"]
    cursor = 2
    for d in dwells_p:
        start = cursor
        branch_entries.append(start + 1)  # change state of first pulse of branch b
        for step_idx in range(1, d + 1):
            labels.append(f"d={d / steps:g}q · {cue.rates_bpm[1]:g} BPM · {step_idx}/{d}")
        cursor += 2 * d
        branch_ranges.append((start, cursor))
    final = cursor
    labels.append(f"Final · {cue.rates_bpm[2]:g} BPM")
    size = final + 2

    q = float(spec["advance_probability"])
    prior_weights = [1.0 / len(dwells_p)] * len(dwells_p)
    transition = [[0.0] * size for _ in range(size)]
    for s in (0, 1):
        transition[0][s] = 1.0 - q
        for entry, w in zip(branch_entries, prior_weights, strict=True):
            transition[entry][s] = q * w
    for (start, stop), d in zip(branch_ranges, dwells_p, strict=True):
        for step_idx in range(d):
            steady = start + 2 * step_idx
            change = steady + 1
            if step_idx + 1 < d:
                dest = start + 2 * (step_idx + 1)
            else:
                dest = final + 1  # enter final change state at exit!
            transition[dest][steady] = transition[dest][change] = 1.0
    transition[final][final] = transition[final][final + 1] = 1.0

    # Column-stochastic verification
    for col in range(size):
        col_sum = sum(transition[row][col] for row in range(size))
        if abs(col_sum - 1.0) > 1e-12:
            raise ValueError(f"Transition column {col} sums to {col_sum}, not 1.0")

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
        rows.append(row)

    packet = engine.packet([1.0] + [0.0] * (size - 1), transition, rows)
    return UncertainDwellStage(
        case=case, packet=packet, gap=gap, rates=cue.rates_bpm,
        candidate_dwells_pulses=dwells_p, branch_entry_states=branch_entries,
        branch_state_ranges=branch_ranges, final_state=final,
        stage_labels=labels, supported_starts=supported,
        dwell_prior=prior_weights, model_sha256=spec["sha256"],
        eight_bar_applied=eight_applied,
    )


def finish_uncertain_dwell_stage(stage, results, observed, before, detail, reference_cuts=None):
    if len(results) != 1:
        raise ValueError("Expected one exact native uncertain-dwell posterior")
    posterior = results[0]["posterior"]
    error = posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    pulse = stage.case.pulse
    steps = pulse.steps

    # Marginals: dwell posterior, onset distribution, exit distribution
    branch_masses = [
        sum(row[entry] for row in posterior)
        for entry in stage.branch_entry_states
    ]
    total_mass = sum(branch_masses)
    if total_mass <= 0:
        raise ValueError("Zero posterior mass across dwell branches")
    dwell_posterior = {
        f"{d / steps:g}": mass / total_mass
        for d, mass in zip(stage.candidate_dwells_pulses, branch_masses, strict=True)
    }
    dwell_entropy = entropy_bits(list(dwell_posterior.values()))
    map_idx = max(range(len(branch_masses)), key=lambda i: branch_masses[i])
    map_dwell_p = stage.candidate_dwells_pulses[map_idx]

    onset_mass = [sum(row[e] for e in stage.branch_entry_states) for row in posterior]
    onset_total = sum(onset_mass)
    onset_probs = [m / onset_total for m in onset_mass]
    onset_cdf = []
    acc = 0.0
    for p in onset_probs:
        acc += p
        onset_cdf.append(acc)
    onset_frame = next((t for t in stage.supported_starts if onset_cdf[t] >= 0.5), stage.supported_starts[-1])

    exit_mass = [row[stage.final_state + 1] for row in posterior]
    exit_total = sum(exit_mass)
    exit_probs = [m / exit_total for m in exit_mass] if exit_total > 0 else [0.0] * len(exit_mass)
    exit_cdf = []
    acc = 0.0
    for p in exit_probs:
        acc += p
        exit_cdf.append(acc)
    exit_frame = next((t for t in range(len(exit_cdf)) if exit_cdf[t] >= 0.5), min(stage.gap[1] - 1, onset_frame + map_dwell_p))

    # Build joint MAP (onset_t, branch_b) -> note exit_t = onset_t + d_b
    best_joint = max(
        (
            (posterior[t][entry], t, d)
            for d, entry in zip(stage.candidate_dwells_pulses, stage.branch_entry_states, strict=True)
            for t in stage.supported_starts
        ),
        key=lambda item: item[0],
    )
    joint_prob, joint_onset_t, joint_dwell_p = best_joint
    cuts = [pulse.tick(onset_frame), pulse.tick(exit_frame)]
    begin, end = stage.gap
    lo, hi = pulse.tick(begin), pulse.tick(end)
    tempomap = {e.tick: e.us_per_quarter for e in before.tempos if not lo <= e.tick < hi}
    tempomap[cuts[0]] = round(60_000_000 / stage.rates[1])
    tempomap[cuts[1]] = stage.case.tempo["truth"][end]
    events = []
    for tick, rate in sorted(tempomap.items()):
        if not events or events[-1].us_per_quarter != rate:
            events.append(Tempo(tick, rate))
    result = replace(before, tempos=tuple(events))

    cut_errors = None
    if reference_cuts is not None:
        cut_errors = [pred - ref for pred, ref in zip(cuts, reference_cuts, strict=True)]

    # Compact 2-rate visual trace (initial/final + pooled intermediate) plus full matrix trace
    rows = [[x / 2 for x in row] for row in stage.packet["likelihoods"]]
    regimes = ["steady", "change"]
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
        "score_excursion_quarters": map_dwell_p / steps,
        "dwell_posterior": dwell_posterior,
        "summary": "Branching uncertain-dwell chain reports joint onset, intermediate duration, and exit marginals.",
    }
    summary = {
        "candidate_dwells_quarters": [d / steps for d in stage.candidate_dwells_pulses],
        "dwell_posterior": dwell_posterior,
        "dwell_entropy_bits": dwell_entropy,
        "map_dwell_quarters": map_dwell_p / steps,
        "joint_map": {
            "onset_tick": pulse.tick(joint_onset_t),
            "dwell_quarters": joint_dwell_p / steps,
            "exit_tick": pulse.tick(joint_onset_t + joint_dwell_p),
            "probability": joint_prob,
        },
        "cut_ticks": cuts,
        "cut_errors_ticks": cut_errors,
        "onset_probs": onset_probs,
        "onset_cdf": onset_cdf,
        "exit_probs": exit_probs,
        "exit_cdf": exit_cdf,
        "eight_bar_applied": stage.eight_bar_applied,
        "native_max_error": error,
    }
    return observed, result, detail | {
        "tempo": detail["tempo"] | {
            "recovered": [e.us_per_quarter for e in engine.clock_series(events, pulse)],
            "recovered_events": [[e.tick, e.us_per_quarter] for e in events],
        },
        "uncertain_dwell": summary,
        "matrix_trace": trace,
        "native_max_error": max(error, detail["native_max_error"]),
    }
