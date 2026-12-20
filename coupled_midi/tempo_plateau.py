"""Infer two tempo cuts from one unplaced, ordered publisher tempo triple."""
from dataclasses import dataclass, replace
from pathlib import Path
import re

from coupled_midi.model import masked_intervals
from coupled_midi.tempo_anchor import finish_anchor, load_anchor_models
from coupled_midi.tempo_gate import HERE
from real_midi import engine
from real_midi.score import Tempo
from real_midi.study import sha
from run import assignments, posterior_check, read_sections

CONNECTIONS = ["state>state", "state>tempo", "meter>order", "order>state", "attack>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(left_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_transition)",
    "likelihood[t] = bracket_support[t] * attack_boundary_factor[t]",
    "cut = first_posterior_median(stage_crossing_probability)",
]
TEMPO = re.compile(r"\\tempo\s+(2|4|8)\s*=\s*(\d+)\b")
MACRO = re.compile(r"(?m)^[ \t]*([A-Za-z]+)[ \t]*=[ \t]*(?:\{[ \t]*)?\\tempo[ \t]+(2|4|8)[ \t]*=[ \t]*(\d+)[ \t]*(?:\})?[ \t]*$")


def load_plateau_models(directory=HERE / "models"):
    specs = load_anchor_models(directory)
    sections, digest = read_sections(directory / "tempo_plateau.gnn.md")
    if (sections["GNNSection"] != ["OrderedTempoPlateauChain"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported ordered tempo graph")
    spec = assignments(sections["InitialParameterization"])
    if (set(spec) != {"advance_probability", "attack_gain", "minimum_step_bpm",
                      "left_anchor_count", "minimum_gap_pulses"}
            or not 0 < spec["advance_probability"] < 1
            or not 0 <= spec["attack_gain"] <= 1 or spec["minimum_step_bpm"] < 1
            or any(type(spec[key]) is not int or spec[key] < 2
                   for key in ("left_anchor_count", "minimum_gap_pulses"))):
        raise ValueError("Invalid ordered tempo parameters")
    return specs | {"tempo_plateau": spec | {"sha256": digest}}


def read_score_rates(path, expected_sha):
    """Read supported playback directives in source order and discard all locations.

    Single-directive macro references are expanded where written. This small
    adapter accepts the pinned editions' local syntax, not arbitrary LilyPond.
    """
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("LilyPond cue source changed")
    score = re.sub(r"%\{.*?%\}|%[^\n]*", "", path.read_text(), flags=re.S)
    macros = {name: (int(unit), int(rate)) for name, unit, rate in MACRO.findall(score)}
    score = MACRO.sub("", score)
    tokens = re.compile(TEMPO.pattern + r"|\\([A-Za-z]+)\b")
    rates = []
    for token in tokens.finditer(score):
        unit, rate, name = token.groups()
        if unit:
            rates.append(int(rate) * 4 / int(unit))
        elif name in macros:
            duration, value = macros[name]
            rates.append(value * 4 / duration)
    return tuple(rates)


def admissions(case, rates, spec):
    tempo, meter = case.tempo, case.meter
    count = spec["left_anchor_count"]
    size = len(tempo["visible"])
    runs = []
    for begin, end in masked_intervals(tempo["visible"]):
        if end >= size or begin < count or end - begin < spec["minimum_gap_pulses"]:
            continue
        left = range(begin - count, begin)
        if not all(tempo["visible"][i] and meter["visible"][i] for i in (*left, end)):
            continue
        if len({tempo["truth"][i] for i in left}) != 1:
            continue
        if len({tuple(meter["truth"][i]) for i in (*left, end)}) != 1:
            continue
        first, last = (60_000_000 / tempo["truth"][i] for i in (begin - 1, end))
        minimum = spec["minimum_step_bpm"]
        triples = {tuple(triple) for triple in zip(rates, rates[1:], rates[2:])
                   if abs(triple[0] - first) < .001 and abs(triple[2] - last) < .001
                   and min(abs(triple[0] - triple[1]), abs(triple[1] - triple[2])) >= minimum
                   and min(triple[0], triple[2]) < triple[1] < max(triple[0], triple[2])}
        if len(triples) == 1:
            runs.append((begin, end, triples.pop()))
    return runs


def ordered_packet(case, begin, end, spec):
    q = spec["advance_probability"]
    transition = [[0.0] * 6 for _ in range(6)]
    for current in range(6):
        stage = current // 2
        transition[stage * 2][current] = 1.0 if stage == 2 else 1 - q
        if stage < 2:
            transition[stage * 2 + 3][current] = q
    ratio = case.notes.steps // case.pulse.steps
    rows = []
    for frame in range(case.pulse.size):
        if frame < begin:
            allowed = (0,)
        elif frame >= end:
            allowed = (4,)
        elif frame == end - 1:
            allowed = (4, 5)
        else:
            allowed = range(6)
        cells = [lane[frame * ratio] for lane in case.cues.values() if frame * ratio < len(lane)]
        fraction = cells.count(1) / max(1, len(cells) - cells.count(None))
        gain = 1 + spec["attack_gain"] * fraction
        rows.append([(gain if state % 2 else 1.0) if state in allowed else 0.0 for state in range(6)])
    return engine.packet([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], transition, rows)


@dataclass
class PlateauCase:
    case: object
    anchor: object
    anchor_fit: list
    admission: tuple | None
    packet: dict | None
    sha256: str

    @property
    def models(self):
        return [self.packet] if self.packet is not None else []


def prepare_plateau(case, anchor_case, anchor_fit, score_rates, specs):
    if case is not anchor_case.recovery.gate_case.case:
        raise ValueError("Tempo plateau requires the paired anchor evidence")
    spec = specs["tempo_plateau"]
    runs = admissions(case, score_rates, spec)
    run = runs[0] if len(runs) == 1 else None
    packet = ordered_packet(case, run[0], run[1], spec) if run is not None else None
    return PlateauCase(case, anchor_case, anchor_fit, run, packet, spec["sha256"])


def cut_positions(posterior, begin, end):
    cut = [next((i for i in range(begin, end) if sum(posterior[i][state:]) >= 0.5), end - 1)
           for state in (2, 4)]
    return min(cut[0], cut[1] - 1), cut[1]


def finish_plateau(stage, results):
    observed, before, detail = finish_anchor(stage.anchor, stage.anchor_fit)
    if len(results) != len(stage.models):
        raise ValueError("Wrong native result count for the ordered tempo graph")
    if stage.admission is None:
        detail["plateau"] = {"gnn_sha256": stage.sha256, "runs": [], "abstained": True}
        return observed, before, detail
    begin, end, rates = stage.admission
    posterior = results[0]["posterior"]
    error = posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    first, second = cut_positions(posterior, begin, end)
    pulse = stage.case.pulse
    cut_ticks = [pulse.tick(i) for i in (first, second)]
    inside = [Tempo(cut_ticks[0], round(60_000_000 / rates[1])),
              Tempo(cut_ticks[1], stage.case.tempo["truth"][end])]
    added = [event for event in before.tempos if not pulse.tick(begin) <= event.tick < pulse.tick(end)] + inside
    events = []
    for event in sorted(added, key=lambda item: item.tick):
        if not events or event.us_per_quarter != events[-1].us_per_quarter:
            events.append(event)
    after = replace(before, tempos=tuple(events))
    detail["tempo"]["recovered"] = [e.us_per_quarter for e in engine.clock_series(events, pulse)]
    detail["tempo"]["recovered_events"] = [[e.tick, e.us_per_quarter] for e in events]
    detail["native_max_error"] = max(error, detail["native_max_error"])
    detail["plateau"] = {"gnn_sha256": stage.sha256, "runs": [[begin, end]], "abstained": False,
                         "cut_frames": [first, second], "cut_ticks": cut_ticks,
                         "rates_bpm": list(rates), "native_max_error": error}
    source = detail["matrix_trace"]
    labels = [f"{rate:g} BPM" for rate in rates]
    regimes = ["steady", "change"]
    emit = [[x / 2 for x in row] for row in stage.packet["likelihoods"]]
    detail["matrix_trace"] = source | {
        "transition": stage.packet["transition"],
        "emission": [[row, [1 - p for p in row]] for row in emit],
        "posterior": [[row[::2], row[1::2]] for row in posterior],
        "state_labels": [f"{rate} · {regime}" for rate in labels for regime in regimes],
        "rate_labels": labels, "regimes": regimes,
        "change_probability": [sum(row[1::2]) for row in posterior],
        "score_rate_order": list(rates), "score_rate_gap": [pulse.tick(begin), pulse.tick(end)],
        "summary": "The publisher supplies an ordered rate list without positions. The native GNN chain encodes the bracket "
                   "and note-attack evidence. Left and right posterior states outside the gap condition the local model.",
    }
    return observed, after, detail
