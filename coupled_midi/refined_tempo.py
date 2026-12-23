"""Add witnessed re-entry evidence to the published tempo-state graph."""
from dataclasses import dataclass
from math import log
from pathlib import Path

from coupled_midi.model import decode_tempo, masked_intervals
from real_midi import engine
from run import assignments, read_sections


HERE = Path(__file__).resolve().parent
CONNECTIONS = ["state>state", "state>tempo", "state>boundary", "state>reentry"]
EQUATIONS = [
    "state[1] ~ Categorical(tempo_regime_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], tempo_regime_transition)",
    "tempo[t] ~ NormalMeanVariance(log(bpm[rate(state[t])]), cue_log_variance)",
    "boundary[t] ~ Bernoulli(boundary_emission_probability[regime(state[t])])",
    "reentry[t] ~ Bernoulli(reentry_emission_probability[regime(state[t])])",
]


def load_tempo_spec(path=HERE / "models" / "refined_tempo.gnn.md"):
    sections, digest = read_sections(path)
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["RefinedTempoBoundaryChain"]
            or sections["Connections"] != CONNECTIONS
            or sections["Equations"] != EQUATIONS):
        raise ValueError(f"Unsupported refined tempo graph: {path}")
    return assignments(sections["InitialParameterization"]) | {"sha256": digest}


def reentry_frames(case, spec):
    """Find attacks immediately following a witnessed rest on the note grid."""
    lanes = [case.cues[lane] for lane in case.active_lanes]
    if not lanes:
        return set()
    ratio = case.notes.steps // case.pulse.steps
    threshold = len(lanes) * spec["minimum_rest_coverage"]
    frames = set()
    rest = 0
    for pulse in range(case.pulse.size):
        first = pulse * ratio
        cells = list(zip(*(lane[first:first + ratio] for lane in lanes), strict=True))
        is_attack = any(1 in cell for cell in cells)
        if is_attack and rest >= spec["minimum_rest_pulses"]:
            frames.add(pulse)
        if cells and all(sum(value is not None for value in cell) >= threshold
                         and 1 not in cell and 2 not in cell for cell in cells):
            rest += 1
        else:
            rest = 0
    return frames


def plateau_frames(case, previous_spec):
    """Find ranges with stable, separated visible rates at both ends."""
    known, visible = case.tempo["truth"], case.tempo["visible"]
    tolerance = previous_spec["anchor_stability_log_tolerance"]
    frames = set()
    for begin, end in masked_intervals(visible):
        if begin < 2 or end + 1 >= len(known) or not visible[begin - 2] or not visible[end + 1]:
            continue
        left, right = known[begin - 1], known[end]
        if (abs(log(left / known[begin - 2])) <= tolerance
                and abs(log(right / known[end + 1])) <= tolerance
                and abs(log(left / right)) >= previous_spec["strong_anchor_log_span"]):
            frames.update(range(begin, end + 1))
    return frames


@dataclass(frozen=True)
class TempoAuxiliary:
    coupled: object
    reentries: tuple
    gnn_sha256: str


def prepare_tempo(baseline_case, coupled_case, spec):
    """Add a positive-only observation to the published clock likelihoods."""
    previous = coupled_case.models[-1]
    reentries = reentry_frames(baseline_case, spec) & plateau_frames(
        baseline_case, coupled_case.specs["tempo_boundary"])
    probabilities = spec["reentry_emission_probability"]
    rows = [[weight * probabilities[state % 2] for state, weight in enumerate(row)]
            if pulse in reentries else row for pulse, row in enumerate(previous["likelihoods"])]
    return engine.packet(previous["prior"], previous["transition"], rows), TempoAuxiliary(
        coupled_case, tuple(sorted(reentries)), spec["sha256"])


def decode_refined_tempo(auxiliary, posterior):
    tempo, changes, cuts = decode_tempo(auxiliary.coupled, posterior)
    return tempo, {
        "refined_tempo_gnn_sha256": auxiliary.gnn_sha256,
        "tempo_reentry_frames": list(auxiliary.reentries),
        "posterior_tempo_change_probability": changes,
        "plateau_cuts": cuts,
    }
