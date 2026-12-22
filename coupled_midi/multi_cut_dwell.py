"""Multi-cut uncertain-dwell ordered-tempo HMM for 3+ cut excursions."""

from dataclasses import dataclass
from fractions import Fraction
import math

from coupled_midi.beyond_eight_bar import _locate_gap, entropy_bits
from coupled_midi.calibrated_dwell import _metric_dwell_prior
from coupled_midi.flat_prior import inhomogeneous_posterior_check
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from run import assignments, read_sections


def load_multi_cut_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "multi_cut_dwell.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "advance_probability", "attack_gain", "bar_multiple_bonus",
        "half_bar_bonus", "quarter_bonus",
    }
    if (sections["GNNSection"] != ["MultiCutDwellTempoSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not 0 < params["advance_probability"] < 1
            or params["attack_gain"] < 0):
        raise ValueError("Unsupported multi-cut dwell graph")
    return params | {"sha256": digest}


@dataclass
class MultiCutDwellStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    stage_labels: list
    stage_candidate_dwells_pulses: list
    stage_candidate_dwells_quarters: list
    stage_prior_weights: list
    stage_branch_entries: list
    stage_branch_ranges: list
    final_state: int
    supported_starts: list
    onset_prior_mode: str
    dwell_prior_mode: str
    mode_name: str
    eight_bar_applied: bool

    @property
    def models(self):
        return [self.packet]


def _resolve_dwells(candidate_dwells_quarters, steps):
    pulses, quarters = [], []
    for dq in candidate_dwells_quarters:
        fp = Fraction(str(dq)) * steps
        if fp.denominator != 1 or fp <= 0:
            raise ValueError(f"Candidate dwell {dq}q is not a positive integer number of pulses")
        pulses.append(int(fp))
        quarters.append(float(dq))
    if len(set(pulses)) != len(pulses):
        raise ValueError("Candidate dwells must be unique")
    return pulses, quarters


def prepare_multi_cut_dwell_stage(
    case, cue, spec, stage_candidate_dwells_quarters, *,
    excerpt_start_tick, onset_prior_mode="flat", dwell_prior_mode="uniform",
    mode_name="multi_cut",
):
    """Build exact branching HMM for an ordered excursion with k>=2 intermediate stages.

    `stage_candidate_dwells_quarters` has one candidate list per intermediate
    stage, so number of cuts is `len(stage_candidate_dwells_quarters) + 1`.
    """
    rates = tuple(float(x) for x in cue.rates_bpm)
    if len(rates) < 4:
        raise ValueError("Multi-cut graph requires at least four ordered rates (3+ cuts)")
    m = len(rates) - 2
    if len(stage_candidate_dwells_quarters) != m:
        raise ValueError(
            f"Expected {m} intermediate dwell candidate lists for {len(rates)} rates, "
            f"got {len(stage_candidate_dwells_quarters)}"
        )
    steps = case.pulse.steps
    stages_pulses = []
    stages_quarters = []
    for candidates in stage_candidate_dwells_quarters:
        p, q = _resolve_dwells(candidates, steps)
        stages_pulses.append(p)
        stages_quarters.append(q)

    min_total = sum(min(p) for p in stages_pulses)
    gap = _locate_gap(case, rates, min_total, 2)
    begin, end = gap
    candidates = list(range(begin, end - min_total))

    # Optional exact eight-bar onset support
    local8 = (cue.eight_bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % (8 * cue.bar_length)
    period8 = 8 * cue.bar_length * steps
    if period8.denominator == 1:
        compatible = [t for t in candidates if t % period8 == local8 * steps]
        supported = compatible if 0 < len(compatible) < len(candidates) else candidates
        eight_applied = 0 < len(compatible) < len(candidates)
    else:
        supported = candidates
        eight_applied = False

    # Per-stage dwell priors
    stage_priors = []
    for quarters in stages_quarters:
        if dwell_prior_mode == "uniform":
            stage_priors.append([1.0 / len(quarters)] * len(quarters))
        elif dwell_prior_mode == "metric":
            stage_priors.append(_metric_dwell_prior(quarters, cue.bar_length, spec))
        else:
            raise ValueError(f"Unsupported dwell_prior_mode: {dwell_prior_mode}")

    # State layout: (0,1)=initial; per stage j, each dwell branch b has 2*d states; (final,final+1)=final
    labels = [f"Initial · {rates[0]:g} BPM"]
    stage_entries, stage_ranges = [], []
    cursor = 2
    for j, (pulses, quarters) in enumerate(zip(stages_pulses, stages_quarters, strict=True), 1):
        entries, ranges = [], []
        for d, dq in zip(pulses, quarters, strict=True):
            start = cursor
            entries.append(start + 1)  # first pulse change state of this branch
            labels.extend(f"Stage {j} · {rates[j]:g} BPM · d={dq:g}q · {s + 1}/{d}" for s in range(d))
            cursor += 2 * d
            ranges.append((start, cursor))
        stage_entries.append(entries)
        stage_ranges.append(ranges)
    final = cursor
    labels.append(f"Final · {rates[-1]:g} BPM")
    size = final + 2
    if size % 2:
        raise ValueError("Internal error: paired state space must be even")

    # Deterministic intra-stage transitions, branching between stages
    base = [[0.0] * size for _ in range(size)]
    for j in range(m):
        for b, ((start, _), d) in enumerate(zip(stage_ranges[j], stages_pulses[j], strict=True)):
            for s_idx in range(d):
                steady = start + 2 * s_idx
                change = steady + 1
                if s_idx + 1 < d:
                    dest = start + 2 * (s_idx + 1)
                    base[dest][steady] = base[dest][change] = 1.0
                elif j + 1 < m:
                    # Last pulse of this branch advances into next stage's chosen branch entry
                    for next_entry, pi in zip(stage_entries[j + 1], stage_priors[j + 1], strict=True):
                        base[next_entry][steady] = pi
                        base[next_entry][change] = pi
                else:
                    # Last intermediate stage exits into final change state
                    base[final + 1][steady] = base[final + 1][change] = 1.0
    base[final][final] = base[final][final + 1] = 1.0

    # Column-stochastic validation for base
    for col in range(2, size):
        total = sum(base[row][col] for row in range(size))
        if abs(total - 1.0) > 1e-12:
            raise ValueError(f"Base transition column {col} sums to {total}")

    ratio = case.notes.steps // steps
    support_set = set(supported)
    first_entries = set(stage_entries[0])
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
            for e in first_entries:
                row[e] = 0.0
        peak = max(row)
        rows.append([value * (1.8 / peak) for value in row] if peak > 1.8 else row)

    prior = [1.0] + [0.0] * (size - 1)
    if onset_prior_mode == "geometric":
        q = float(spec["advance_probability"])
        mat = [r.copy() for r in base]
        for s in (0, 1):
            mat[0][s] = 1.0 - q
            for entry, pi in zip(stage_entries[0], stage_priors[0], strict=True):
                mat[entry][s] = q * pi
        packet = {"prior": prior, "transition": mat, "likelihoods": rows}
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
                    for entry, pi in zip(stage_entries[0], stage_priors[0], strict=True):
                        mat[entry][s] = h * pi
            else:
                mat[0][0] = mat[0][1] = 1.0
                mat[final][final] = mat[final][final + 1] = 1.0
            # Validate column sums after override
            for col in range(size):
                total = sum(mat[row][col] for row in range(size))
                if abs(total - 1.0) > 1e-12:
                    raise ValueError(f"Flat transition column {col} at t={t} sums to {total}")
            transitions.append(mat)
        packet = {"prior": prior, "transitions": transitions, "likelihoods": rows}
    else:
        raise ValueError(f"Unsupported onset_prior_mode: {onset_prior_mode}")

    return MultiCutDwellStage(
        case=case, packet=packet, gap=gap, rates=rates, stage_labels=labels,
        stage_candidate_dwells_pulses=stages_pulses,
        stage_candidate_dwells_quarters=stages_quarters,
        stage_prior_weights=stage_priors,
        stage_branch_entries=stage_entries, stage_branch_ranges=stage_ranges,
        final_state=final, supported_starts=supported,
        onset_prior_mode=onset_prior_mode, dwell_prior_mode=dwell_prior_mode,
        mode_name=mode_name, eight_bar_applied=eight_applied,
    )


def _median_frame(dist, candidates=None):
    total = sum(dist)
    if total <= 0:
        return candidates[-1] if candidates else 0
    search = candidates if candidates is not None else range(len(dist))
    acc = 0.0
    normalized = [v / total for v in dist]
    for t in search:
        acc += normalized[t]
        if acc >= 0.5:
            return t
    return search[-1]


def _tick_to_frame(case, tick):
    for t in range(case.pulse.size):
        if case.pulse.tick(t) == tick:
            return t
    raise ValueError(f"Tick {tick} is not aligned to the pulse grid")


def summarize_multi_cut_dwell(stage, posterior, reference_cuts):
    err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    pulse = stage.case.pulse
    steps = pulse.steps
    ppq = stage.case.score.ppq
    n_cuts = len(stage.stage_branch_entries) + 1
    if len(reference_cuts) != n_cuts:
        raise ValueError(f"Expected {n_cuts} reference cuts, got {len(reference_cuts)}")

    # Per-stage dwell posteriors from branch-entry masses
    dwell_posteriors, dwell_entropies, map_dwells, expected_dwells = [], [], [], []
    for stage_idx, entries in enumerate(stage.stage_branch_entries):
        masses = [sum(row[e] for row in posterior) for e in entries]
        total = sum(masses)
        if total <= 0:
            raise ValueError(f"Zero posterior mass on stage {stage_idx} branches")
        weights = [m / total for m in masses]
        dwell_posteriors.append({
            f"{d / steps:g}": w
            for d, w in zip(stage.stage_candidate_dwells_pulses[stage_idx], weights, strict=True)
        })
        dwell_entropies.append(entropy_bits(weights))
        best = max(range(len(weights)), key=lambda i: (weights[i], -i))
        map_dwells.append(stage.stage_candidate_dwells_pulses[stage_idx][best] / steps)
        expected_dwells.append(sum(
            (d / steps) * w for d, w in zip(stage.stage_candidate_dwells_pulses[stage_idx], weights, strict=True)
        ))

    # Cut distributions: onset, interior stage entries, final exit
    cut_distributions = []
    onset_mass = [sum(row[e] for e in stage.stage_branch_entries[0]) for row in posterior]
    cut_distributions.append(onset_mass)
    for stage_idx in range(1, len(stage.stage_branch_entries)):
        entries = stage.stage_branch_entries[stage_idx]
        cut_distributions.append([sum(row[e] for e in entries) for row in posterior])
    cut_distributions.append([row[stage.final_state + 1] for row in posterior])

    # Decode medians: onset restricted to supported starts, other cuts over full range
    onset_list = list(stage.supported_starts)
    frames = [
        _median_frame(cut_distributions[0], onset_list),
        *(_median_frame(cut_distributions[i]) for i in range(1, len(cut_distributions) - 1)),
        _median_frame(cut_distributions[-1]),
    ]
    cut_ticks = [pulse.tick(f) for f in frames]
    cut_errors_ticks = [pred - ref for pred, ref in zip(cut_ticks, reference_cuts, strict=True)]
    cut_errors_quarters = [e / ppq for e in cut_errors_ticks]

    # Probability mass placed exactly on each true cut
    true_frames = [_tick_to_frame(stage.case, ref) for ref in reference_cuts]
    probs_on_true_cuts = []
    for dist, frame in zip(cut_distributions, true_frames, strict=True):
        total = sum(dist)
        probs_on_true_cuts.append(dist[frame] / total if total > 0 else 0.0)

    # True dwell path marginal probability: product? Report posterior on each true stage branch
    true_stage_probs = []
    for stage_idx, (entries, ref_pair) in enumerate(
        zip(stage.stage_branch_entries, zip(reference_cuts, reference_cuts[1:]), strict=True)
    ):
        true_d = (_tick_to_frame(stage.case, ref_pair[1]) - _tick_to_frame(stage.case, ref_pair[0]))
        pulses = stage.stage_candidate_dwells_pulses[stage_idx]
        if true_d not in pulses:
            true_stage_probs.append(0.0)
            continue
        b = pulses.index(true_d)
        masses = [sum(row[e] for row in posterior) for e in entries]
        total = sum(masses)
        true_stage_probs.append((masses[b] / total if total > 0 else 0.0))

    mode = f"{stage.mode_name}"
    return {
        "mode": mode,
        "onset_prior_mode": stage.onset_prior_mode,
        "dwell_prior_mode": stage.dwell_prior_mode,
        "eight_bar_applied": stage.eight_bar_applied,
        "stage_candidate_dwells_quarters": stage.stage_candidate_dwells_quarters,
        "stage_dwell_posteriors": dwell_posteriors,
        "stage_dwell_entropies_bits": dwell_entropies,
        "stage_map_dwell_quarters": map_dwells,
        "stage_expected_dwell_quarters": expected_dwells,
        "true_stage_branch_posteriors": true_stage_probs,
        "cut_ticks": cut_ticks,
        "cut_errors_ticks": cut_errors_ticks,
        "cut_errors_quarters": cut_errors_quarters,
        "exact": all(e == 0 for e in cut_errors_ticks),
        "cut_errors_exact_quarters": all(e == 0 for e in cut_errors_quarters),
        "prob_on_true_cuts": probs_on_true_cuts,
        "mean_prob_on_true_cuts": sum(probs_on_true_cuts) / len(probs_on_true_cuts),
        "native_max_error": err,
    }
