"""Publisher two-bar residue as additional support on an existing native chain."""
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.bar_phase import (
    BarCue,
    BarStage,
    finish_bar_sequence,
    load_bar_model,
    prepare_bar_sequence,
    read_bar_sequence,
    strip_tempo,
    voice_body,
)
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO
from coupled_midi.tempo_return_phase import PARTIAL, checked_preroll, tempo_value
from coupled_midi.tempo_return_timing import TEMPO_TOKEN, blank, explicit_skip_duration
from real_midi import engine
from run import assignments, read_sections

CONNECTIONS = ["state>state", "state>rate", "dwell>state", "bar_phase>state",
               "cycle_phase>state", "cycle_period>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = bar_phase_likelihood[t] * cycle_entry_support[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_cycle_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "score_cycle.gnn.md")
    if (sections["GNNSection"] != ["ScoreCycleTempoSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS
            or assignments(sections["InitialParameterization"]) != {"cycle_bars": 2}):
        raise ValueError("Unsupported score-cycle graph")
    return {"bar": load_bar_model(directory), "cycle_bars": 2, "sha256": digest}


@dataclass(frozen=True)
class CycleCue:
    bar: BarCue
    period: Fraction
    residue: Fraction


def read_cycle_sequence(path, expected_sha, record):
    """Check the source proof and keep only the longer repeating residue."""
    path = Path(path)
    bar = read_bar_sequence(path, expected_sha, record)
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    lines = score.splitlines(keepends=True)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    _, start, voice = voice_body(score, lines, record["voice_start_line"])
    rate = Fraction(str(record["source_rates_bpm"][1]))
    candidates = [m for m in TEMPO_TOKEN.finditer(voice)
                  if tempo_value(m, macros) == rate
                  and score.count("\n", 0, start + m.start()) + 1 == record["source_line"]]
    if len(candidates) != 1:
        raise ValueError("Expected one score-cycle entry directive at the verified line")
    prefix = [voice_body(score, lines, i)[2] for i in record.get("prefix_voice_start_lines", [])]
    prefix.append(voice[:candidates[0].start()])
    total = checked_preroll(score.splitlines(), record)
    total += sum(explicit_skip_duration(strip_tempo(PARTIAL.sub("", part), macros)) for part in prefix)
    period = 2 * bar.cycle
    residue = total % period
    if residue != Fraction(str(record["score_cycle_phase_quarters"])) or residue % bar.cycle != bar.bar_phase:
        raise ValueError("Registered two-bar residue disagrees with the verified publisher sequence")
    return CycleCue(bar, period, residue)


@dataclass
class CycleStage(BarStage):
    bar_starts: list
    cycle_applied: bool
    cycle_period: Fraction
    cycle_residue: Fraction
    cycle_local_residue: Fraction
    cycle_sha256: str


def prepare_cycle_sequence(case, cue, spec, use_cycle, *, excerpt_start_tick):
    baseline = prepare_bar_sequence(case, cue.bar, spec["bar"], True, excerpt_start_tick=excerpt_start_tick)
    steps = case.pulse.steps
    local = (cue.residue - Fraction(excerpt_start_tick, case.score.ppq)) % cue.period
    period = cue.period * steps
    bar_period = cue.bar.cycle * steps
    bar_starts = [t for t in baseline.quarter_starts if t % bar_period == baseline.local_bar_phase * steps]
    compatible = [t for t in bar_starts if t % period == local * steps]
    a, b = baseline.gap
    meter = case.meter
    verified_meter = all(meter["visible"][i] and tuple(meter["truth"][i]) == cue.bar.meter for i in (a - 2, a - 1, b))
    applied = (use_cycle and period.denominator == 1 and verified_meter
               and cue.period == spec["cycle_bars"] * cue.bar.cycle
               and baseline.supported_starts == bar_starts and 0 < len(compatible) < len(bar_starts))
    if applied:
        original = baseline.packet
        rows = [[0 if state == 3 and t not in compatible else x for state, x in enumerate(row)]
                for t, row in enumerate(original["likelihoods"])]
        packet = engine.packet(original["prior"], original["transition"], rows)
        baseline = replace(baseline, packet=packet, supported_starts=compatible)
    return CycleStage(**vars(baseline), bar_starts=bar_starts, cycle_applied=applied, cycle_period=cue.period,
                      cycle_residue=cue.residue, cycle_local_residue=local, cycle_sha256=spec["sha256"])


def finish_cycle_sequence(stage, results, observed, before, detail):
    observed, after, result = finish_bar_sequence(stage, results, observed, before, detail)
    result["sequence"].update(bar_starts=stage.bar_starts, cycle_applied=stage.cycle_applied,
                              score_cycle_gnn_sha256=stage.cycle_sha256)
    if stage.cycle_applied:
        phase, length = float(stage.cycle_residue), float(stage.cycle_period)
        result["sequence"].update(score_cycle_phase_quarters=phase, score_cycle_length_quarters=length,
                                  local_cycle_phase_quarters=float(stage.cycle_local_residue))
        result["matrix_trace"].update(
            score_cycle_phase_quarters=phase, score_cycle_length_quarters=length,
            summary=("Two-bar score support prunes incompatible first entries that share one-bar phase. "
                     "Both RxInfer arms use identical native transitions, durations and observed MIDI."),
        )
    return observed, after, result
