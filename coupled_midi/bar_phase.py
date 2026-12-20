"""Condition the ordered tempo graph on a longer repeating metrical phase."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import floor
from pathlib import Path
import re

from coupled_midi.offquarter_sequence import (
    SequenceStage,
    finish_sequence,
    load_sequence_model,
    prepare_sequence,
)
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO
from coupled_midi.tempo_return_phase import PARTIAL, VOICE_START, checked_preroll, tempo_value
from coupled_midi.tempo_return_timing import TEMPO_TOKEN, blank, explicit_skip_duration
from real_midi import engine
from real_midi.study import sha
from run import assignments, read_sections

CONNECTIONS = ["state>state", "state>rate", "dwell>state", "quarter_phase>state",
               "bar_cycle>state", "bar_phase>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = quarter_phase_likelihood[t] * bar_entry_support[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_bar_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "bar_phase.gnn.md")
    if (sections["GNNSection"] != ["ScoreBarPhaseSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS
            or assignments(sections["InitialParameterization"]) != {"bar_support": 1}):
        raise ValueError("Unsupported bar-phase GNN")
    return {"sequence": load_sequence_model(directory), "sha256": digest}


def voice_body(score, lines, line):
    opener = VOICE_START.match(lines[line - 1])
    if opener is None:
        raise ValueError("Expected a named literal LilyPond playback voice")
    offset = sum(map(len, lines[:line - 1])) + opener.end()
    name = lines[line - 1].split("=", 1)[0].strip()
    return name, offset, score[offset:score.index("}", offset)]


def strip_tempo(text, macros):
    return TEMPO_TOKEN.sub(lambda token: "" if tempo_value(token, macros) is not None else token[0], text)


@dataclass(frozen=True)
class BarCue:
    sequence: tuple
    meter: tuple
    cycle: Fraction
    bar_phase: Fraction


def read_bar_sequence(path, expected_sha, record):
    """Validate the score sequence and retain only repeating metrical residues."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher bar-phase source changed")
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    lines = score.splitlines(keepends=True)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    rates = tuple(Fraction(str(x)) for x in record["source_rates_bpm"])
    midi = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    dwells = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if (not 3 <= len(rates) <= 8 or len(dwells) != len(rates) - 2 or min(dwells) <= 0
            or midi not in (rates, tuple(map(floor, rates))) or min(midi) <= 0
            or any(a == b for a, b in zip(midi, midi[1:]))):
        raise ValueError("Expected a valid publisher sequence and explicit tempo quantization")
    meter_line = lines[record["meter_source_line"] - 1]
    signature = re.search(r"\\time\s+(\d+)\s*/\s*(\d+)", meter_line)
    if signature is None or tuple(map(int, signature.groups())) != tuple(record["bar_meter"]):
        raise ValueError("Registered bar cycle disagrees with the source time signature")
    meter = tuple(map(int, signature.groups()))
    cycle = Fraction(4 * meter[0], meter[1])
    name, offset, voice = voice_body(score, lines, record["voice_start_line"])
    prior = [voice_body(score, lines, n) for n in record.get("prefix_voice_start_lines", [])]
    if prior:
        definition = lines[record["composition_line"] - 1]
        body = re.fullmatch(r"\s*[A-Za-z][A-Za-z0-9]*\s*=\s*\{\s*((?:\\[A-Za-z][A-Za-z0-9]*\s*)+)\}\s*",
                            definition)
        order = [*([voice_name for voice_name, _, _ in prior]), name]
        if body is None or re.findall(r"\\([A-Za-z][A-Za-z0-9]*)", body[1]) != order:
            raise ValueError("Playback prefix modules disagree with the declared voice composition")
    tokens = [(m, value) for m in TEMPO_TOKEN.finditer(voice) if (value := tempo_value(m, macros)) is not None]
    start = [
        i for i, (token, _) in enumerate(tokens)
        if score.count("\n", 0, offset + token.start()) + 1 == record["source_line"]
        and tuple(value for _, value in tokens[i:i + len(rates) - 1]) == rates[1:]
    ]
    if len(start) != 1:
        raise ValueError("The registered sequence does not match the selected playback voice")
    i = start[0]
    prior_rates = [value for _, _, part in prior for token in TEMPO_TOKEN.finditer(part)
                   if (value := tempo_value(token, macros)) is not None]
    antecedent = prior_rates + [value for _, value in tokens[:i]]
    if not antecedent or antecedent[-1] != rates[0]:
        raise ValueError("Left rate is not established by the selected playback path")
    cuts = [token for token, _ in tokens[i:i + len(rates) - 1]]
    actual = tuple(explicit_skip_duration(voice[a.end():b.start()]) for a, b in zip(cuts, cuts[1:]))
    if actual != dwells:
        raise ValueError("Registered dwell lengths disagree with literal score spacers")
    durations = [part for _, _, part in prior] + [voice[:cuts[0].start()]]
    total = checked_preroll(score.splitlines(), record)
    total += sum(explicit_skip_duration(strip_tempo(PARTIAL.sub("", part), macros)) for part in durations)
    phase, bar_phase = total % 1, total % cycle
    if phase != Fraction(str(record["phase_quarters"])) or bar_phase != Fraction(str(record["bar_phase_quarters"])):
        raise ValueError("Registered phase residues disagree with the score playback path")
    return BarCue((tuple(map(float, midi)), dwells, phase), meter, cycle, bar_phase)


@dataclass
class BarStage(SequenceStage):
    quarter_starts: list
    bar_applied: bool
    cycle: Fraction
    bar_phase: Fraction
    local_bar_phase: Fraction
    model_sha256: str


def prepare_bar_sequence(case, cue, spec, use_bar, *, excerpt_start_tick):
    baseline = prepare_sequence(case, cue.sequence, spec["sequence"], use_phase=True)
    steps = case.pulse.steps
    local = (cue.bar_phase - Fraction(excerpt_start_tick, case.score.ppq)) % cue.cycle
    quarter_starts = [t for t in baseline.candidate_starts if t % steps == cue.sequence[2] * steps]
    cycle_pulses = cue.cycle * steps
    begin, end = baseline.gap
    clock_meter = case.meter
    anchors = (begin - 2, begin - 1, end)
    meter_agrees = all(clock_meter["visible"][i] and tuple(clock_meter["truth"][i]) == cue.meter for i in anchors)
    compatible = [t for t in quarter_starts if t % cycle_pulses == local * steps]
    applied = use_bar and cycle_pulses.denominator == 1 and meter_agrees and 0 < len(compatible) < len(quarter_starts)
    if applied:
        original = baseline.packet
        rows = [[0 if state == 3 and t not in compatible else weight for state, weight in enumerate(row)]
                for t, row in enumerate(original["likelihoods"])]
        packet = engine.packet(original["prior"], original["transition"], rows)
        baseline = replace(baseline, packet=packet, supported_starts=compatible)
    return BarStage(**vars(baseline), quarter_starts=quarter_starts, bar_applied=applied, cycle=cue.cycle,
                    bar_phase=cue.bar_phase, local_bar_phase=local, model_sha256=spec["sha256"])


def finish_bar_sequence(stage, results, observed, before, detail):
    observed, after, result = finish_sequence(stage, results, observed, before, detail)
    sequence = result["sequence"]
    sequence.update(
        quarter_starts=stage.quarter_starts,
        bar_applied=stage.bar_applied,
        gnn_sha256=stage.model_sha256,
    )
    if stage.bar_applied:
        phase, cycle = float(stage.bar_phase), float(stage.cycle)
        sequence.update(score_bar_phase_quarters=phase, score_bar_cycle_quarters=cycle,
                        local_bar_phase_quarters=float(stage.local_bar_phase))
        result["matrix_trace"].update(
            score_bar_phase_quarters=phase,
            score_bar_cycle_quarters=cycle,
            summary=("Bar-phase support removes first entries incompatible with the verified recurring position. "
                     "The RxInfer graph retains exactly the same transition and dwell timing as quarter-phase recovery."),
        )
    return observed, after, result
