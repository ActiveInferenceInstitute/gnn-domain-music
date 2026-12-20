"""Native paired phase conditioning for ordered, possibly nonreversible tempo cues."""
from dataclasses import dataclass, replace
from fractions import Fraction
from math import floor
from pathlib import Path
import re

from coupled_midi.model import masked_intervals
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO
from coupled_midi.tempo_return_phase import PARTIAL, VOICE_START, checked_preroll, tempo_value
from coupled_midi.tempo_return_timing import TEMPO_TOKEN, blank, explicit_skip_duration
from real_midi import engine
from real_midi.score import Tempo
from real_midi.study import sha
from run import assignments, posterior_check, read_sections

CONNECTIONS = ["state>state", "state>rate", "dwell>state", "phase>state", "attack>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * onset_support[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_sequence_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "offquarter_sequence.gnn.md")
    if (sections["GNNSection"] != ["OrderedScorePhaseSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported ordered sequence graph")
    params = assignments(sections["InitialParameterization"])
    if (set(params) != {"advance_probability", "attack_gain", "quarter_onset_gain",
                       "maximum_dwell_pulses", "left_anchor_count"}
            or not 0 < params["advance_probability"] < 1
            or params["left_anchor_count"] != 2 or not 1 <= params["maximum_dwell_pulses"] <= 32
            or not 0 <= params["attack_gain"] <= 1 or not 0 <= params["quarter_onset_gain"] <= 4):
        raise ValueError("Invalid ordered sequence parameters")
    return params | {"sha256": digest}


def read_sequence(path, expected_sha, record):
    """Verify publisher rate order, explicit intermediate skips and onset remainder."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher sequence source changed")
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    source = score.splitlines(keepends=True)
    rates = tuple(Fraction(str(x)) for x in record["source_rates_bpm"])
    midi = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    lengths = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if (not 3 <= len(rates) <= 8 or len(lengths) != len(rates) - 2
            or midi not in (rates, tuple(map(floor, rates))) or min(midi) <= 0
            or any(a == b for a, b in zip(midi, midi[1:])) or min(lengths) <= 0):
        raise ValueError("Expected a valid publisher sequence and supported MIDI tempo quantization")
    target, start = record["source_line"], record["voice_start_line"]
    if not 1 <= start <= target <= len(source):
        raise ValueError("Invalid sequence evidence lines")
    opener = VOICE_START.match(source[start - 1]) or re.match(r"\s*\\new\s+Staff\s*\{", source[start - 1])
    if opener is None:
        raise ValueError("Expected a linear playback voice or dedicated tempo staff")
    start_offset = sum(map(len, source[:start - 1])) + opener.end()
    # This adapter verifies a single linear voice. Text in other voices is untimed context.
    after = score.index("}", start_offset)
    voice = score[start_offset:after]
    tokens = [(m, v) for m in TEMPO_TOKEN.finditer(voice) if (v := tempo_value(m, macros)) is not None]
    indices = [
        i for i in range(1, len(tokens) - len(rates) + 2)
        if tuple(v for _, v in tokens[i - 1:i + len(rates) - 1]) == rates
        and score.count("\n", 0, start_offset + tokens[i][0].start()) + 1 == target
    ]
    if len(indices) != 1:
        raise ValueError("Ordered rates do not match the registered playback voice")
    i = indices[0]
    cuts = [match for match, _ in tokens[i:i + len(rates) - 1]]
    actual = tuple(explicit_skip_duration(voice[a.end():b.start()]) for a, b in zip(cuts, cuts[1:]))
    if actual != lengths:
        raise ValueError("Registered dwell lengths disagree with literal score spacers")
    prefix = PARTIAL.sub("", voice[:cuts[0].start()])
    prefix = TEMPO_TOKEN.sub(lambda m: "" if tempo_value(m, macros) is not None else m[0], prefix)
    phase = (checked_preroll(score.splitlines(), record) + explicit_skip_duration(prefix)) % 1
    if phase != Fraction(str(record["phase_quarters"])):
        raise ValueError("Registered phase disagrees with the score playback voice")
    return tuple(map(float, midi)), lengths, phase


@dataclass
class SequenceStage:
    case: object
    packet: dict
    gap: tuple
    rates: tuple
    offsets: list
    stage_labels: list
    cut_states: list
    candidate_starts: list
    supported_starts: list
    phase: Fraction
    phase_applied: bool

    @property
    def models(self):
        return [self.packet]


def prepare_sequence(case, cue, spec, use_phase):
    rates, lengths, phase = cue
    pulse = case.pulse
    dwell = [length * pulse.steps for length in lengths]
    total = sum(dwell)
    if any(x.denominator != 1 for x in dwell) or total > spec["maximum_dwell_pulses"]:
        raise ValueError("Dwell must fit the native pulse grid")
    dwell = list(map(int, dwell))
    total = int(total)
    tempo, meter = case.tempo, case.meter
    gaps = []
    for begin, end in masked_intervals(tempo["visible"]):
        if begin < spec["left_anchor_count"] or end >= pulse.size or end - begin <= total:
            continue
        anchors = (begin - 2, begin - 1, end)
        if not all(tempo["visible"][i] and meter["visible"][i] for i in anchors):
            continue
        if len({tuple(meter["truth"][i]) for i in anchors}) != 1:
            continue
        if any(abs(60_000_000 / tempo["truth"][i] - bpm) >= .002
               for i, bpm in zip(anchors, (rates[0], rates[0], rates[-1]), strict=True)):
            continue
        gaps.append((begin, end))
    if len(gaps) != 1:
        raise ValueError("Expected one masked sequence with compatible visible clock anchors")
    begin, end = gaps[0]
    candidates = list(range(begin, end - total))
    compatible = [i for i in candidates if i % pulse.steps == phase * pulse.steps]
    if not compatible:
        raise ValueError("Verified phase does not fit the registered mask")
    applied = use_phase and len(compatible) < len(candidates)
    support = compatible if applied else candidates
    offsets = [0]
    labels = [f"Initial · {rates[0]:g} BPM"]
    for index, (bpm, length) in enumerate(zip(rates[1:-1], dwell, strict=True), 1):
        labels.extend(f"Stage {index} · {bpm:g} BPM · {i + 1}/{length}" for i in range(length))
        offsets.append(offsets[-1] + length)
    labels.append(f"Final · {rates[-1]:g} BPM")
    cuts = [2 * (offset + 1) for offset in offsets]
    final = cuts[-1]
    size = final + 2
    transition = [[0.0] * size for _ in range(size)]
    q = spec["advance_probability"]
    for state in (0, 1):
        transition[0][state] = 1 - q
        transition[3][state] = q
    for state in range(2, final, 2):
        dest = state + 2
        dest += dest in cuts
        transition[dest][state] = transition[dest][state + 1] = 1
    transition[final][final] = transition[final][final + 1] = 1
    rows = []
    ratio = case.notes.steps // pulse.steps
    for t in range(pulse.size):
        cell = t * ratio
        visible = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        attack = 1 + spec["attack_gain"] * visible.count(1) / max(1, len(visible))
        if t < begin:
            allowed = (0,)
        elif t >= end:
            allowed = (final,)
        elif t == end - 1:
            allowed = (final, final + 1)
        else:
            allowed = range(size)
        row = [(attack if state % 2 else 1.0) if state in allowed else 0.0 for state in range(size)]
        if t not in support:
            row[3] = 0
        elif not applied and t % pulse.steps == 0:
            row[3] *= 1 + spec["quarter_onset_gain"]
        rows.append(row)
    packet = engine.packet([1.0] + [0.0] * (size - 1), transition, rows)
    return SequenceStage(case, packet, (begin, end), rates, offsets, labels, cuts, candidates, support, phase, applied)


def finish_sequence(stage, results, observed, before, detail):
    if len(results) != 1:
        raise ValueError("Expected one exact native sequence posterior")
    posterior = results[0]["posterior"]
    error = posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    cdf = [sum(row[2:]) for row in posterior]
    onset = next((t for t in stage.supported_starts if cdf[t] >= .5), stage.supported_starts[-1])
    cut_frames = [onset + offset for offset in stage.offsets]
    begin, end = stage.gap
    pulse = stage.case.pulse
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
    tempo = detail["tempo"] | {
        "recovered": [e.us_per_quarter for e in engine.clock_series(events, pulse)],
        "recovered_events": [[e.tick, e.us_per_quarter] for e in events],
    }
    rows = [[x / 2 for x in row] for row in stage.packet["likelihoods"]]
    regimes = ["steady", "change"]
    trace = detail["matrix_trace"] | {
        "transition": stage.packet["transition"],
        "emission": [[row, [1 - p for p in row]] for row in rows],
        "posterior": [[row[::2], row[1::2]] for row in posterior],
        "rate_labels": stage.stage_labels,
        "state_labels": [f"{label} · {regime}" for label in stage.stage_labels for regime in regimes],
        "regimes": regimes,
        "change_probability": [sum(row[1::2]) for row in posterior],
        "score_rate_order": list(stage.rates),
        "score_rate_gap": [lo, hi],
        "score_excursion_quarters": stage.offsets[-1] / pulse.steps,
        "summary": ("The generalized duration chain decodes the entrance and places every cut by the "
                    "fixed score dwells. Compare the soft quarter prior with explicit phase support."),
    }
    trace.pop("score_excursion_phase", None)
    if stage.phase_applied:
        trace["score_excursion_phase"] = float(stage.phase)
    sequence = {
        "cut_ticks": cuts, "cut_frames": cut_frames, "rates_bpm": list(stage.rates),
        "cut_state_starts": stage.cut_states, "runs": [[begin, end]],
        "candidate_starts": stage.candidate_starts, "supported_starts": stage.supported_starts,
        "native_max_error": error, "phase_applied": stage.phase_applied,
        "source_phase_quarters": float(stage.phase) if stage.phase_applied else None,
        "onset_cdf": cdf,
    }
    return observed, result, detail | {"tempo": tempo, "sequence": sequence, "matrix_trace": trace,
                                      "native_max_error": max(error, detail["native_max_error"])}
