"""Verified eight-bar support for the four-bar ordered tempo model."""

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from coupled_midi.four_bar import (
    FourBarCue, FourBarStage, finish_four_bar_sequence, load_four_bar_model,
    prepare_four_bar_sequence,
)
from coupled_midi.eight_bar_source import publisher_sequence
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from run import assignments, read_sections

CONNECTIONS = [
    "state>state", "state>rate", "dwell>state", "four_bar_phase>state",
    "eight_bar_phase>state", "eight_bar_period>state", "state>cut",
]
EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = four_bar_likelihood[t] * eight_bar_entry_support[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_eight_bar_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "eight_bar.gnn.md")
    params = assignments(sections["InitialParameterization"])
    if (sections["GNNSection"] != ["EightBarTempoSequence"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS
            or params != {"eight_bar_period_bars": 8, "entry_state_index": 3}):
        raise ValueError("Unsupported eight-bar graph")
    return params | {"four_bar": load_four_bar_model(directory), "sha256": digest}


@dataclass(frozen=True)
class EightBarCue:
    four_bar: FourBarCue
    period: Fraction
    residue: Fraction


def read_eight_bar_sequence(path, expected_sha, record):
    """Recheck the publisher clock and discard its absolute position."""
    four_bar, total = publisher_sequence(Path(path), expected_sha, record)
    period = four_bar.period * 2
    residue = total % period
    if residue != Fraction(str(record["eight_bar_phase_quarters"])) or residue % four_bar.period != four_bar.residue:
        raise ValueError("Registered eight-bar residue disagrees with the publisher playback proof")
    return EightBarCue(four_bar, period, residue)


@dataclass
class EightBarStage(FourBarStage):
    four_bar_starts: list
    eight_bar_applied: bool
    eight_bar_period: Fraction
    eight_bar_residue: Fraction
    eight_bar_local_residue: Fraction
    eight_bar_sha256: str


def prepare_eight_bar_sequence(case, cue, spec, use_eight_bar, *, excerpt_start_tick):
    baseline = prepare_four_bar_sequence(
        case, cue.four_bar, spec["four_bar"], True, excerpt_start_tick=excerpt_start_tick,
    )
    prior_starts = baseline.supported_starts
    steps = case.pulse.steps
    local = (cue.residue - Fraction(excerpt_start_tick, case.score.ppq)) % cue.period
    period = cue.period * steps
    parent_period = cue.four_bar.period * steps
    valid_parent = all(t % parent_period == baseline.four_bar_local_residue * steps for t in prior_starts)
    compatible = [t for t in prior_starts if t % period == local * steps]
    begin, end = baseline.gap
    meter = case.meter
    witnessed = all(meter["visible"][i] and tuple(meter["truth"][i]) == cue.four_bar.cycle.bar.meter
                    for i in (begin - 2, begin - 1, end))
    applied = (use_eight_bar and valid_parent and witnessed and period.denominator == 1
               and cue.period == spec["eight_bar_period_bars"] * cue.four_bar.cycle.bar.cycle
               and cue.residue % cue.four_bar.period == cue.four_bar.residue
               and 0 < len(compatible) < len(prior_starts))
    if applied:
        prior = baseline.packet
        entry_state = spec["entry_state_index"]
        retained = set(compatible)
        rows = [[0.0 if state == entry_state and t not in retained else weight
                 for state, weight in enumerate(row)] for t, row in enumerate(prior["likelihoods"])]
        packet = engine.packet(prior["prior"], prior["transition"], rows)
        baseline = replace(baseline, packet=packet, supported_starts=compatible)
    return EightBarStage(**vars(baseline), four_bar_starts=prior_starts, eight_bar_applied=applied,
                         eight_bar_period=cue.period, eight_bar_residue=cue.residue,
                         eight_bar_local_residue=local, eight_bar_sha256=spec["sha256"])


def finish_eight_bar_sequence(stage, results, observed, before, detail):
    observed, after, result = finish_four_bar_sequence(stage, results, observed, before, detail)
    evidence = {
        "four_bar_starts": stage.four_bar_starts,
        "eight_bar_applied": stage.eight_bar_applied,
        "eight_bar_gnn_sha256": stage.eight_bar_sha256,
    }
    result["sequence"].update(evidence)
    if stage.eight_bar_applied:
        evidence.update(score_eight_bar_phase_quarters=float(stage.eight_bar_residue),
                        score_eight_bar_length_quarters=float(stage.eight_bar_period),
                        local_eight_bar_phase_quarters=float(stage.eight_bar_local_residue))
        result["sequence"].update(evidence)
        result["matrix_trace"].update(
            evidence,
            summary="Eight-bar support distinguishes four-bar aliases while keeping the RxInfer transition fixed.",
        )
    return observed, after, result
