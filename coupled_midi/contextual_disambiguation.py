"""Experiment 2: Sixteen-bar score-info control vs. symbolic contextual inference and ablations."""

from dataclasses import replace
import math

from coupled_midi.beyond_eight_bar import (
    BoundaryStage, build_chain_packet, entropy_bits, finish_boundary_stage,
    load_boundary_model, onset_distribution, prepare_boundary_stage,
)
from coupled_midi.tempo_gate import HERE
from run import assignments, read_sections

FEATURE_FAMILIES = ("attack", "bass", "harmonic", "phrase")

CONTEXT_CONNECTIONS = [
    "state>state", "state>rate", "dwell>state", "attack_feature>state",
    "bass_feature>state", "harmonic_feature>state", "phrase_feature>state", "state>cut",
]
CONTEXT_EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "context_factor[t] = exp(clip(sum_f(w_f * z_f[t]), -max_log_odds, max_log_odds))",
    "likelihood[t] = eight_bar_likelihood[t] * context_factor[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_contextual_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "contextual_onset.gnn.md")
    params = assignments(sections["InitialParameterization"])
    expected = {
        "attack_weight", "bass_weight", "harmonic_weight", "phrase_weight",
        "window_pulses", "max_log_odds", "entry_state_index",
    }
    if (sections["GNNSection"] != ["ContextualOnsetSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONTEXT_CONNECTIONS
            or sections["Equations"] != CONTEXT_EQUATIONS
            or set(params) != expected):
        raise ValueError("Unsupported contextual onset graph")
    return params | {"sha256": digest}


def load_sixteen_bar_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "sixteen_bar.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if (sections["GNNSection"] != ["SixteenBarTempoSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or params != {"sixteen_bar_period_bars": 16, "entry_state_index": 3}):
        raise ValueError("Unsupported sixteen-bar control graph")
    return params | {"sha256": digest}


def _lane_pitch(lane_name):
    if isinstance(lane_name, tuple):
        return int(lane_name[-1])
    return int(lane_name.rsplit(":", 1)[-1])


def _visible_window_stats(case, start_pulse, end_pulse, ratio):
    """Aggregate ONLY visible note attacks, active bass pitch, and pitch-class vector."""
    n_pulses = case.pulse.size
    lo = max(0, start_pulse)
    hi = min(n_pulses, end_pulse)
    attacks = 0
    total_cells = 0
    pitches = []
    pcs = [0.0] * 12
    for name, lane in case.cues.items():
        pitch = _lane_pitch(name)
        pc = pitch % 12
        for t in range(lo, hi):
            c0 = t * ratio
            for c in range(c0, min(len(lane), c0 + ratio)):
                val = lane[c]
                if val is None:
                    continue
                total_cells += 1
                if val == 1:
                    attacks += 1
                    pitches.append(pitch)
                    pcs[pc] += 1.0
                elif val == 2:
                    pitches.append(pitch)
                    pcs[pc] += 0.5
    density = attacks / max(1, total_cells)
    bass = min(pitches) if pitches else None
    return density, bass, pcs


def _cosine_novelty(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)
    return 1.0 - max(0.0, min(1.0, sim))


def _jaccard_novelty(a, b):
    sa = {i for i, v in enumerate(a) if v > 0}
    sb = {i for i, v in enumerate(b) if v > 0}
    if not sa and not sb:
        return 0.0
    return 1.0 - len(sa & sb) / len(sa | sb)


def extract_symbolic_features(case, support_pulses, window_pulses=4):
    """Extract 4 symbolic feature families strictly from visible note cues (no hidden tempo/meter)."""
    ratio = case.notes.steps // case.pulse.steps
    raw = {fam: {} for fam in FEATURE_FAMILIES}
    for t in support_pulses:
        d_prev, b_prev, pc_prev = _visible_window_stats(case, t - window_pulses, t, ratio)
        d_next, b_next, pc_next = _visible_window_stats(case, t, t + window_pulses, ratio)
        _, _, pc_prev2 = _visible_window_stats(case, t - 2 * window_pulses, t, ratio)
        raw["attack"][t] = abs(d_next - d_prev)
        raw["bass"][t] = abs(b_next - b_prev) / 12.0 if (b_prev is not None and b_next is not None) else 0.0
        raw["harmonic"][t] = _jaccard_novelty(pc_prev, pc_next)
        raw["phrase"][t] = _cosine_novelty(pc_prev2, pc_next)
    return raw


def _standardize(values_by_pulse):
    vals = list(values_by_pulse.values())
    if len(vals) < 2:
        return {t: 0.0 for t in values_by_pulse}
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    if sd < 1e-12:
        return {t: 0.0 for t in values_by_pulse}
    return {t: (v - mu) / sd for t, v in values_by_pulse.items()}


def prepare_contextual_stage(case, cue, boundary_spec, context_spec, *, excerpt_start_tick, active_families=FEATURE_FAMILIES):
    """Score surviving eight-bar starts using visible symbolic features without adding hard zeros."""
    base = prepare_boundary_stage(case, cue, boundary_spec, "eight_bar", excerpt_start_tick=excerpt_start_tick)
    support = base.supported_starts
    w = int(context_spec["window_pulses"])
    raw_features = extract_symbolic_features(case, support, window_pulses=w)
    z_features = {fam: _standardize(raw_features[fam]) for fam in FEATURE_FAMILIES}
    weights = {
        "attack": float(context_spec["attack_weight"]),
        "bass": float(context_spec["bass_weight"]),
        "harmonic": float(context_spec["harmonic_weight"]),
        "phrase": float(context_spec["phrase_weight"]),
    }
    cap = float(context_spec["max_log_odds"])
    entry_weights = {}
    log_odds = {}
    for t in support:
        score = sum(weights[fam] * z_features[fam][t] for fam in active_families)
        clipped = max(-cap, min(cap, score))
        log_odds[t] = clipped
        entry_weights[t] = math.exp(clipped)

    seq = boundary_spec["sequence"]
    dwell_pulses = [int(length * case.pulse.steps) for length in cue.dwell_quarters]
    packet, offsets, labels, cuts = build_chain_packet(
        case, base.gap, cue.rates_bpm, dwell_pulses, support, seq, entry_weights=entry_weights
    )
    rules = list(base.entry_rules)
    for t in support:
        rules[t] = (
            f"Retained with symbolic context factor exp({log_odds[t]:+.3f})={entry_weights[t]:.3f} "
            f"(families={','.join(active_families) or 'none'})"
        )
    stage = replace(
        base,
        packet=packet,
        level="contextual",
        entry_rules=rules,
        model_sha256=context_spec["sha256"],
    )
    diagnostics = {
        "active_families": list(active_families),
        "raw_features_by_tick": {fam: {str(case.pulse.tick(t)): v for t, v in d.items()} for fam, d in raw_features.items()},
        "z_features_by_tick": {fam: {str(case.pulse.tick(t)): v for t, v in d.items()} for fam, d in z_features.items()},
        "log_odds_by_tick": {str(case.pulse.tick(t)): v for t, v in log_odds.items()},
        "likelihood_factor_by_tick": {str(case.pulse.tick(t)): v for t, v in entry_weights.items()},
        "hazard_neutral_posterior_by_tick": _hazard_neutral_probs(case, support, entry_weights),
    }
    return stage, diagnostics


def _hazard_neutral_probs(case, support, entry_weights):
    total = sum(entry_weights[t] for t in support)
    if total <= 0:
        return {}
    return {str(case.pulse.tick(t)): entry_weights[t] / total for t in support}


def ablation_configs():
    """Return full, leave-one-family-out, and single-family-only ablation configs."""
    configs = [("full", FEATURE_FAMILIES)]
    for fam in FEATURE_FAMILIES:
        configs.append((f"minus_{fam}", tuple(f for f in FEATURE_FAMILIES if f != fam)))
    for fam in FEATURE_FAMILIES:
        configs.append((f"only_{fam}", (fam,)))
    return configs
