"""Onset-conditioned sparse run-length multi-cut dwell state graph.

Fixes the path-prior dilution identified in the multi-cut study: onset prior
is exactly uniform over admissible reaches 1/|S| under flat telescoping hazards,
and each onset conditions its dwell-path prior on branch combinations that fit
inside the bracket. States are sparse run-length segments shared over prefixes
with equal cumulative offset.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math

from coupled_midi.beyond_eight_bar import (
    _compatible_starts, _locate_gap, entropy_bits,
)
from coupled_midi.calibrated_dwell import _metric_dwell_prior
from coupled_midi.flat_prior import inhomogeneous_posterior_check
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from run import assignments, read_sections


def load_conditioned_dwell_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "conditioned_sparse_dwell.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "advance_probability", "attack_gain", "bar_multiple_bonus",
        "half_bar_bonus", "quarter_bonus", "max_states",
    }
    if (sections["GNNSection"] != ["OnsetConditionedDwellSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or set(params) != expected
            or not 0 < params["advance_probability"] < 1
            or params["attack_gain"] < 0
            or not 8 <= params["max_states"] <= 4096):
        raise ValueError("Unsupported onset-conditioned dwell graph")
    return params | {"sha256": digest}


@dataclass
class ConditionedDwellStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    stage_candidate_dwells_pulses: list
    stage_candidate_dwells_quarters: list
    stage_prior_weights: list
    supported_starts: list
    onset_state_sets: dict
    onset_entry_states: dict
    onset_states_by_stage: dict
    onset_final_states: dict
    onset_paths: dict
    state_labels: list
    state_count: int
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


def prepare_conditioned_dwell_stage(
    case, cue, spec, stage_candidate_dwells_quarters, *,
    excerpt_start_tick, onset_prior_mode="flat", dwell_prior_mode="uniform",
    mode_name="conditioned",
):
    rates = tuple(float(x) for x in cue.rates_bpm)
    if len(rates) < 4:
        raise ValueError("Conditioned multi-cut graph requires at least four ordered rates (3+ cuts)")
    m = len(rates) - 2
    if len(stage_candidate_dwells_quarters) != m:
        raise ValueError("Stage candidate dwell count must equal len(rates) - 2")
    steps = case.pulse.steps
    stages_pulses, stages_quarters = [], []
    for candidates in stage_candidate_dwells_quarters:
        p, q = _resolve_dwells(candidates, steps)
        stages_pulses.append(p)
        stages_quarters.append(q)

    min_total = sum(min(p) for p in stages_pulses)
    gap = _locate_gap(case, rates, min_total, 2)
    begin, end = gap
    candidates = list(range(begin, end - min_total))
    ppq = case.score.ppq
    q_starts, _, _ = _compatible_starts(candidates, steps, Fraction(1), cue.quarter_phase, excerpt_start_tick, ppq)
    b_starts, _, _ = _compatible_starts(q_starts, steps, cue.bar_length, cue.bar_phase, excerpt_start_tick, ppq)
    c_starts, _, _ = _compatible_starts(b_starts, steps, 2 * cue.bar_length, cue.two_bar_phase, excerpt_start_tick, ppq)
    f_starts, _, _ = _compatible_starts(c_starts, steps, 4 * cue.bar_length, cue.four_bar_phase, excerpt_start_tick, ppq)
    e_starts, _, ok8 = _compatible_starts(f_starts, steps, 8 * cue.bar_length, cue.eight_bar_phase, excerpt_start_tick, ppq)
    supported = e_starts if (ok8 and e_starts) else f_starts
    if not supported:
        raise ValueError("No admissible eight-bar onset starts")

    stage_priors = []
    for quarters in stages_quarters:
        if dwell_prior_mode == "uniform":
            stage_priors.append([1.0 / len(quarters)] * len(quarters))
        elif dwell_prior_mode == "metric":
            stage_priors.append(_metric_dwell_prior(quarters, cue.bar_length, spec))
        else:
            raise ValueError(f"Unsupported dwell_prior_mode: {dwell_prior_mode}")

    # Build per-onset conditioned sparse state layout
    state_labels = ["Initial"]
    cursor = 1
    onset_state_sets = {}
    onset_entry = {}
    onset_by_stage = {}
    onset_final = {}
    onset_paths = {}
    onset_meta = {}

    for t0 in supported:
        room = end - 1 - t0
        @lru_cache(maxsize=None)
        def completion(j, cumulative):
            if cumulative > room:
                return 0.0
            if j == m:
                return 1.0
            return sum(
                pi * completion(j + 1, cumulative + d)
                for d, pi in zip(stages_pulses[j], stage_priors[j], strict=True)
                if cumulative + d <= room
            )
        z_value = completion(0, 0)
        if z_value <= 0:
            continue
        # Feasible branch combinations and normalizer
        feasible = []
        for combo in product(*(range(len(p)) for p in stages_pulses)):
            total = sum(stages_pulses[j][b] for j, b in enumerate(combo))
            if t0 + total <= end - 1:
                weight = 1.0
                for j, b in enumerate(combo):
                    weight *= stage_priors[j][b]
                feasible.append((combo, total, weight))
        if not feasible:
            continue
        z_enum = sum(weight for _, _, weight in feasible)
        if abs(z_enum - z_value) > 1e-12:
            raise ValueError("Conditioned dwell normalizer mismatch")

        states = set()
        totals = set()
        for combo, total, _ in feasible:
            cumulative = 0
            for j, b in enumerate(combo):
                states.add((j, cumulative, b))
                cumulative += stages_pulses[j][b]
            totals.add(total)
        ordered_states = sorted(states)
        key_to_state = {}
        for j, cumulative, b in ordered_states:
            key_to_state[(j, cumulative, b)] = cursor
            dq = stages_quarters[j][b]
            d_pulses = stages_pulses[j][b]
            labels = (
                f"onset@{case.pulse.tick(t0)} · stage{j + 1} · {rates[j + 1]:g} BPM · "
                f"cum={case.pulse.tick(t0 + cumulative)} · d={dq:g}q/{d_pulses}p"
            )
            state_labels.append(labels)
            cursor += 1
        final_map = {}
        for total in sorted(totals):
            final_map[total] = cursor
            state_labels.append(f"onset@{case.pulse.tick(t0)} · Final · {rates[-1]:g} BPM · exit={case.pulse.tick(t0 + total)}")
            cursor += 1

        entry_probs = []
        for b, d in enumerate(stages_pulses[0]):
            if completion(1, d) <= 0 or d > room:
                continue
            prob = stage_priors[0][b] * completion(1, d) / z_value
            entry_probs.append((key_to_state[(0, 0, b)], prob))
        if abs(sum(p for _, p in entry_probs) - 1.0) > 1e-12:
            raise ValueError("Conditioned entry branch probabilities do not sum to one")

        # Next-branch transition weights for each sparse state
        transitions_from = {}
        for j, cumulative, b in ordered_states:
            d = stages_pulses[j][b]
            exits = cumulative + d
            if j == m - 1:
                transitions_from[(j, cumulative, b)] = [(final_map[exits], 1.0)]
            else:
                denom = completion(j + 1, exits)
                if denom <= 0:
                    raise ValueError("Infeasible conditioned state")
                options = []
                for b_next, d_next in enumerate(stages_pulses[j + 1]):
                    nxt_cum = exits + d_next
                    if nxt_cum > room:
                        continue
                    h_next = completion(j + 2, nxt_cum)
                    if h_next <= 0:
                        continue
                    weight = stage_priors[j + 1][b_next] * h_next / denom
                    options.append((key_to_state[(j + 1, exits, b_next)], weight))
                if not options or abs(sum(w for _, w in options) - 1.0) > 1e-12:
                    raise ValueError("Conditioned next-branch weights do not sum to one")
                transitions_from[(j, cumulative, b)] = options

        onset_state_sets[t0] = [key_to_state[key] for key in ordered_states] + list(final_map.values())
        onset_entry[t0] = entry_probs
        onset_by_stage[t0] = {
            j: [(cumulative, b, key_to_state[(j, cumulative, b)])
                for (jj, cumulative, b) in ordered_states if jj == j]
            for j in range(m)
        }
        onset_final[t0] = final_map
        onset_paths[t0] = [
            {"combo": list(combo), "total_pulses": total, "prior_given_onset": weight / z_value}
            for combo, total, weight in feasible
        ]
        onset_meta[t0] = {
            "room": room, "normalizer": z_value, "feasible_combinations": len(feasible),
            "key_to_state": key_to_state, "ordered_states": ordered_states,
            "final_map": final_map, "transitions_from": transitions_from,
            "entry_states": entry_probs,
        }

    size = cursor
    if size > int(spec["max_states"]):
        raise ValueError(f"State count {size} exceeds max_states={spec['max_states']}")
    if not onset_state_sets:
        raise ValueError("No feasible onset in bracket")
    supported = sorted(onset_state_sets)

    # Build time-inhomogeneous sparse transitions
    prior = [1.0] + [0.0] * (size - 1)
    remaining = {t0: len(supported) - i for i, t0 in enumerate(supported)}
    support_set = set(supported)

    def identity(size):
        mat = [[0.0] * size for _ in range(size)]
        for col in range(size):
            mat[col][col] = 1.0
        return mat

    def apply_scheduled(mat, t):
        for t0 in supported:
            meta = onset_meta[t0]
            for key, state in meta["key_to_state"].items():
                j, cumulative, b = key
                exits = cumulative + stages_pulses[j][b]
                if t == t0 + exits:
                    mat[state][state] = 0.0
                    for nxt, weight in meta["transitions_from"][key]:
                        mat[nxt][state] = weight
        return mat

    if onset_prior_mode == "flat":
        transitions = []
        for t in range(1, case.pulse.size):
            mat = identity(size)
            if t in support_set:
                h = 1.0 / remaining[t]
                mat[0][0] = 1.0 - h
                for state, prob in onset_meta[t]["entry_states"]:
                    mat[state][0] = h * prob
            else:
                mat[0][0] = 1.0
            apply_scheduled(mat, t)
            for col in range(size):
                total = sum(mat[row][col] for row in range(size))
                if abs(total - 1.0) > 1e-12:
                    raise ValueError(f"Conditioned transition column {col} at t={t} sums to {total}")
            transitions.append(mat)
        packet_transition = {"transitions": transitions}
    elif onset_prior_mode == "geometric":
        q = float(spec["advance_probability"])
        # Geometric survival-bias negative control: initial mass decays by (1-q) at
        # each supported onset pulse and enters there with q times conditioned branches.
        transitions = []
        for t in range(1, case.pulse.size):
            step = identity(size)
            if t in support_set:
                step[0][0] = 1.0 - q
                for state, prob in onset_meta[t]["entry_states"]:
                    step[state][0] = q * prob
            else:
                step[0][0] = 1.0
            apply_scheduled(step, t)
            for col in range(size):
                total = sum(step[row][col] for row in range(size))
                if abs(total - 1.0) > 1e-12:
                    raise ValueError(f"Geometric conditioned column {col} at t={t} sums to {total}")
            transitions.append(step)
        packet_transition = {"transitions": transitions}
    else:
        raise ValueError(f"Unsupported onset_prior_mode: {onset_prior_mode}")

    # Emissions: bracket support + attack factor on each cut start frame.
    ratio = case.notes.steps // steps
    attack_gain = float(spec["attack_gain"])
    allowed_final_states = {
        state for t0 in supported for state in onset_final[t0].values()
    }
    cut_frame_state = {}
    for t0 in supported:
        meta = onset_meta[t0]
        for (j, cumulative, b), state in meta["key_to_state"].items():
            cut_frame_state[(t0 + cumulative, state)] = True
        for total, state in meta["final_map"].items():
            cut_frame_state[(t0 + total, state)] = True
    rows = []
    for t in range(case.pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1.0 + attack_gain * visible.count(1) / max(1, len(visible))
        if t < begin:
            allowed = {0}
        elif t >= end - 1:
            allowed = allowed_final_states
        else:
            allowed = None
        row = [0.0] * size
        for state in range(size):
            if allowed is not None and state not in allowed:
                continue
            row[state] = attack if (t, state) in cut_frame_state else 1.0
        peak = max(row)
        rows.append([value * (1.8 / peak) for value in row] if peak > 1.8 else row)

    packet = {"prior": prior, "likelihoods": rows} | packet_transition
    return ConditionedDwellStage(
        case=case, packet=packet, gap=gap, rates=rates,
        stage_candidate_dwells_pulses=stages_pulses,
        stage_candidate_dwells_quarters=stages_quarters,
        stage_prior_weights=stage_priors, supported_starts=supported,
        onset_state_sets=onset_state_sets, onset_entry_states=onset_entry,
        onset_states_by_stage=onset_by_stage, onset_final_states=onset_final,
        onset_paths=onset_paths,
        state_labels=state_labels, state_count=size,
        onset_prior_mode=onset_prior_mode, dwell_prior_mode=dwell_prior_mode,
        mode_name=mode_name, eight_bar_applied=bool(e_starts and len(supported) < len(candidates)),
    )


def _median_frame(dist, candidates):
    total = sum(dist)
    if total <= 0:
        raise ValueError("Zero probability mass for cut distribution")
    search = list(candidates)
    acc = 0.0
    for t in search:
        acc += dist[t] / total
        if acc >= 0.5:
            return t
    return search[-1]


def summarize_conditioned_dwell(stage, posterior, reference_cuts):
    err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    pulse = stage.case.pulse
    steps = pulse.steps
    ppq = stage.case.score.ppq
    n_cuts = len(stage.stage_candidate_dwells_pulses) + 1
    if len(reference_cuts) != n_cuts:
        raise ValueError(f"Expected {n_cuts} reference cuts, got {len(reference_cuts)}")
    m = len(stage.stage_candidate_dwells_pulses)
    n = pulse.size

    # Onset posterior: partition of final-frame posterior mass by onset block.
    onset_mass = {}
    for t0 in stage.supported_starts:
        onset_mass[t0] = sum(posterior[n - 1][state] for state in stage.onset_state_sets[t0])
    total_onset = sum(onset_mass.values())
    onset_dist = {t0: onset_mass[t0] / total_onset for t0 in stage.supported_starts}

    # Stage branch posteriors: entry-frame posterior mass on each sparse stage state.
    stage_branch_mass = []
    for j in range(m):
        per_branch = [0.0] * len(stage.stage_candidate_dwells_pulses[j])
        total_j = 0.0
        for t0 in stage.supported_starts:
            for cumulative, b, state in stage.onset_states_by_stage[t0][j]:
                mass = posterior[t0 + cumulative][state]
                per_branch[b] += mass
                total_j += mass
        if total_j <= 0:
            raise ValueError(f"Zero posterior mass for stage {j} branches")
        weights = [value / total_j for value in per_branch]
        stage_branch_mass.append({
            f"{d / steps:g}": w
            for d, w in zip(stage.stage_candidate_dwells_pulses[j], weights, strict=True)
        })

    # Cut distributions: index 0 onset, 1..m-1 interior stage entries, m final exit.
    cut_dists = [{t: onset_dist[t] for t in stage.supported_starts}]
    for j in range(1, m):
        dist = [0.0] * n
        for t0 in stage.supported_starts:
            for cumulative, b, state in stage.onset_states_by_stage[t0][j]:
                dist[t0 + cumulative] += posterior[t0 + cumulative][state]
        cut_dists.append(dist)
    exit_dist = [0.0] * n
    for t0 in stage.supported_starts:
        for total_d, state in stage.onset_final_states[t0].items():
            frame = t0 + total_d
            exit_dist[frame] += posterior[frame][state]
    cut_dists.append(exit_dist)

    frames = []
    onset_frame = _median_frame(
        [onset_dist.get(t, 0.0) for t in range(n)], sorted(stage.supported_starts),
    )
    frames.append(onset_frame)
    for idx in range(1, m):
        frames.append(_median_frame(cut_dists[idx], range(n)))
    frames.append(_median_frame(exit_dist, range(n)))
    cut_ticks = [pulse.tick(frame) for frame in frames]
    errors_ticks = [pred - ref for pred, ref in zip(cut_ticks, reference_cuts, strict=True)]
    errors_quarters = [e / ppq for e in errors_ticks]
    probs_true_cuts = []
    for idx, (dist, ref_tick) in enumerate(zip(cut_dists, reference_cuts, strict=True)):
        total = sum(dist.values()) if isinstance(dist, dict) else sum(dist)
        # locate reference frame
        true_frame = next((t for t in range(n) if pulse.tick(t) == ref_tick), None)
        if true_frame is None:
            raise ValueError(f"Reference cut tick {ref_tick} is not on pulse grid")
        value = dist.get(true_frame, 0.0) if isinstance(dist, dict) else dist[true_frame]
        probs_true_cuts.append(value / total if total > 0 else 0.0)

    map_idx = [
        max(range(len(stage.stage_candidate_dwells_pulses[j])),
            key=lambda b: (stage_branch_mass[j][f"{stage.stage_candidate_dwells_pulses[j][b] / steps:g}"], -b))
        for j in range(m)
    ]
    true_stage_weights = []
    for j in range(m):
        # true stage dwell from adjacent reference cuts
        true_pulses = (reference_cuts[j + 1] - reference_cuts[j]) // (ppq // steps)
        candidates = stage.stage_candidate_dwells_pulses[j]
        if true_pulses in candidates:
            true_stage_weights.append(stage_branch_mass[j][f"{true_pulses / steps:g}"])
        else:
            true_stage_weights.append(0.0)

    return {
        "mode": stage.mode_name,
        "onset_prior_mode": stage.onset_prior_mode,
        "dwell_prior_mode": stage.dwell_prior_mode,
        "eight_bar_applied": stage.eight_bar_applied,
        "state_count": stage.state_count,
        "stage_candidate_dwells_quarters": stage.stage_candidate_dwells_quarters,
        "stage_dwell_posteriors": stage_branch_mass,
        "stage_dwell_entropies_bits": [entropy_bits(list(d.values())) for d in stage_branch_mass],
        "stage_map_dwell_quarters": [
            stage.stage_candidate_dwells_pulses[j][map_idx[j]] / steps for j in range(m)
        ],
        "true_stage_branch_posteriors": true_stage_weights,
        "onset_posterior_by_tick": {str(pulse.tick(t0)): p for t0, p in sorted(onset_dist.items())},
        "cut_ticks": cut_ticks,
        "cut_errors_ticks": errors_ticks,
        "cut_errors_quarters": errors_quarters,
        "exact": all(e == 0 for e in errors_ticks),
        "prob_on_true_cuts": probs_true_cuts,
        "mean_prob_on_true_cuts": sum(probs_true_cuts) / len(probs_true_cuts),
        "prob_true_onset": onset_dist.get(next(t0 for t0 in stage.supported_starts if pulse.tick(t0) == reference_cuts[0]), 0.0),
        "onset_entropy_bits": entropy_bits([onset_dist[t] for t in stage.supported_starts]),
        "native_max_error": err,
    }


def summarize_path_posterior(stage, reference_cuts, *, advance_probability=0.14):
    """Exact joint posterior over complete (onset, branch-path) hypotheses.

    Determines every hidden state sequence once onset and branch choices are
    fixed, so path weights are prior_path * product_t likelihood[t][state_t].
    """
    pulse = stage.case.pulse
    steps = pulse.steps
    n = pulse.size
    likelihoods = stage.packet["likelihoods"]
    m = len(stage.stage_candidate_dwells_pulses)
    supported = stage.supported_starts
    if stage.onset_prior_mode == "flat":
        onset_prior = {t0: 1.0 / len(supported) for t0 in supported}
    elif stage.onset_prior_mode == "geometric":
        q = float(advance_probability)
        onset_prior = {
            t0: (1.0 - q) ** index * q for index, t0 in enumerate(sorted(supported))
        }
    else:
        raise ValueError(f"Unsupported onset prior {stage.onset_prior_mode}")

    hypotheses = []
    for t0 in supported:
        stage_lookup = {
            (j, cumulative, b): state
            for j in range(m)
            for cumulative, b, state in stage.onset_states_by_stage[t0][j]
        }
        for path in stage.onset_paths[t0]:
            combo = path["combo"]
            total = path["total_pulses"]
            state_seq = [0] * n
            cumulative = 0
            for j, b in enumerate(combo):
                d = stage.stage_candidate_dwells_pulses[j][b]
                state = stage_lookup[(j, cumulative, b)]
                start = t0 + cumulative
                for t in range(start, min(n, start + d)):
                    state_seq[t] = state
                cumulative += d
            final_state = stage.onset_final_states[t0][total]
            for t in range(t0 + total, n):
                state_seq[t] = final_state
            emission = 1.0
            for t in range(n):
                emission *= likelihoods[t][state_seq[t]]
                if emission == 0.0:
                    break
            prior_weight = onset_prior[t0] * path["prior_given_onset"]
            hypotheses.append({
                "onset_t0": t0, "onset_tick": pulse.tick(t0), "combo": combo,
                "total_pulses": total,
                "dwell_quarters": [
                    stage.stage_candidate_dwells_pulses[j][b] / steps
                    for j, b in enumerate(combo)
                ],
                "cut_ticks": [pulse.tick(t0)] + [
                    pulse.tick(t0 + sum(stage.stage_candidate_dwells_pulses[j][b] for j, b in enumerate(combo[:i + 1])))
                    for i in range(m)
                ],
                "prior_probability": prior_weight,
                "unnormalized": prior_weight * emission,
            })
    total_weight = sum(h["unnormalized"] for h in hypotheses)
    if total_weight <= 0:
        raise ValueError("Zero posterior mass across complete paths")
    for h in hypotheses:
        h["posterior_probability"] = h["unnormalized"] / total_weight
    best = max(hypotheses, key=lambda h: (h["posterior_probability"], -h["onset_tick"], tuple(-x for x in h["dwell_quarters"])))
    onset_masses = {}
    for t0 in supported:
        onset_masses[str(pulse.tick(t0))] = sum(
            h["posterior_probability"] for h in hypotheses if h["onset_t0"] == t0
        )
    cut_marginals = []
    for cut_idx in range(m + 1):
        masses = {}
        for h in hypotheses:
            tick = str(h["cut_ticks"][cut_idx])
            masses[tick] = masses.get(tick, 0.0) + h["posterior_probability"]
        cut_marginals.append({k: masses[k] for k in sorted(masses, key=lambda x: int(x))})
    stage_branch = []
    for j in range(m):
        masses = {f"{d / steps:g}": 0.0 for d in stage.stage_candidate_dwells_pulses[j]}
        for h in hypotheses:
            key = f"{h['dwell_quarters'][j]:g}"
            masses[key] += h["posterior_probability"]
        stage_branch.append(masses)
    true_ticks = [str(x) for x in reference_cuts]
    prob_true_cuts = [
        cut_marginals[idx].get(true_ticks[idx], 0.0) for idx in range(m + 1)
    ]
    return {
        "path_count": len(hypotheses),
        "path_map": {
            "onset_tick": best["onset_tick"],
            "dwell_quarters": best["dwell_quarters"],
            "cut_ticks": best["cut_ticks"],
            "posterior_probability": best["posterior_probability"],
        },
        "path_map_exact": best["cut_ticks"] == list(reference_cuts),
        "path_map_onset_exact": best["cut_ticks"][0] == reference_cuts[0],
        "onset_posterior_by_tick": onset_masses,
        "prob_true_onset_path": onset_masses.get(true_ticks[0], 0.0),
        "cut_marginals_by_tick": cut_marginals,
        "prob_on_true_cuts_path": prob_true_cuts,
        "stage_branch_posteriors_path": stage_branch,
        "true_stage_branch_posteriors_path": [
            stage_branch[j][f"{(reference_cuts[j + 1] - reference_cuts[j]) / (pulse.ppq // steps) / steps:g}"]
            if f"{(reference_cuts[j + 1] - reference_cuts[j]) / (pulse.ppq // steps) / steps:g}" in stage_branch[j] else 0.0
            for j in range(m)
        ],
        "all_hypotheses": hypotheses,
    }
