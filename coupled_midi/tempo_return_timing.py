"""Place a score-assisted tempo excursion using a fixed-duration RxInfer chain."""
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO, TEMPO
from coupled_midi.tempo_return import finish_return, load_return_models
from real_midi import engine
from real_midi.score import Tempo
from real_midi.study import sha
from run import assignments, posterior_check, read_sections

CONNECTIONS = ["state>state", "state>tempo", "order>state", "duration>state",
               "attack>state", "grid>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_base_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], duration_transition)",
    "likelihood[t] = bracket_support[t] * attack_boundary_factor[t] * quarter_onset_factor[t]",
    "onset = first_posterior_median(excursion_crossing_probability)",
    "return_cut = onset + excursion_pulses",
]
SKIP = re.compile(r"s(1|2|4|8|16|32|64)(\.{0,3})(?:\*(\d+)(?:/(\d+))?)?(?![\w.])")
DYNAMIC = re.compile(r"\\(?:[pfm]{1,5}|cr|decr|[!<>])(?![A-Za-z])")
TEMPO_TOKEN = re.compile(TEMPO.pattern + r"|\\([A-Za-z]+)\b")


def load_timing_models(directory=HERE / "models"):
    specs = load_return_models(directory)
    sections, digest = read_sections(directory / "tempo_return_timing.gnn.md")
    if (sections["GNNSection"] != ["DurationConditionedTempoReturn"]
            or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS):
        raise ValueError("Unsupported duration-conditioned return graph")
    spec = assignments(sections["InitialParameterization"])
    if (set(spec) != {"advance_probability", "attack_gain", "quarter_onset_gain",
                      "maximum_excursion_pulses"}
            or not 0 < spec["advance_probability"] < 1
            or not 0 <= spec["attack_gain"] <= 1 or not 0 <= spec["quarter_onset_gain"] <= 4
            or type(spec["maximum_excursion_pulses"]) is not int
            or not 1 <= spec["maximum_excursion_pulses"] <= 32):
        raise ValueError("Invalid return timing parameters")
    return specs | {"tempo_return_timing": spec | {"sha256": digest}}


def blank(match):
    return re.sub(r"[^\n]", " ", match[0])


def explicit_skip_duration(span):
    span = DYNAMIC.sub("", span).strip()
    duration = Fraction()
    while span:
        skip = SKIP.match(span)
        if skip is None:
            raise ValueError("Expected explicit LilyPond spacer durations between the tempo directives")
        unit, dots, repeats, denominator = skip.groups()
        dotted = sum((Fraction(1, 2**j) for j in range(len(dots) + 1)), Fraction())
        duration += Fraction(4, int(unit)) * dotted * Fraction(int(repeats or 1), int(denominator or 1))
        span = span[skip.end():].strip()
    return duration


def read_timing_cues(path, expected_sha, registered_cues):
    """Verify the registered skip duration against the publisher file.

    Source line numbers select the evidence for audit. The returned
    tuples contain rates and relative excursion length only.
    """
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("LilyPond timing source changed")
    if not registered_cues:
        return ()
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    score = MACRO.sub(blank, score)
    tokens = []
    for token in TEMPO_TOKEN.finditer(score):
        unit, rate, name = token.groups()
        if unit:
            tokens.append((token, Fraction(4 * int(rate), int(unit))))
        elif name in macros:
            tokens.append((token, macros[name]))

    cues = []
    for cue in registered_cues:
        rates = tuple(Fraction(str(bpm)) for bpm in cue["rates_bpm"])
        expected = Fraction(str(cue["duration_quarters"]))
        line = cue["source_line"]
        if not (len(rates) == 3 and rates[0] == rates[2] != rates[1] and expected > 0):
            raise ValueError("Invalid registered return timing cue")
        witnessed = set()
        for (before, previous), (token, current), (after, upcoming) in zip(tokens, tokens[1:], tokens[2:]):
            if (previous, current, upcoming) != rates or score.count("\n", 0, token.start()) + 1 != line:
                continue
            witnessed.add(explicit_skip_duration(score[token.end():after.start()]))
        if witnessed != {expected}:
            raise ValueError(f"Registered excursion duration disagrees with the score at line {line}")
        cues.append((tuple(float(bpm) for bpm in rates), expected))
    return tuple(cues)


def duration_packet(case, begin, end, dwell, spec):
    size = (dwell + 2) * 2
    returned = size - 2
    q = spec["advance_probability"]
    transition = [[0.0] * size for _ in range(size)]
    for current in (0, 1):
        transition[0][current] = 1 - q
        transition[3][current] = q
    for stage in range(1, dwell + 1):
        next_state = returned + 1 if stage == dwell else (stage + 1) * 2
        for current in (stage * 2, stage * 2 + 1):
            transition[next_state][current] = 1.0
    transition[returned][returned] = transition[returned][returned + 1] = 1.0

    ratio = case.notes.steps // case.pulse.steps
    rows = []
    for frame in range(case.pulse.size):
        if frame < begin:
            allowed = (0,)
        elif frame >= end:
            allowed = (returned,)
        elif frame == end - 1:
            allowed = (returned, returned + 1)
        else:
            allowed = range(size)
        cell = frame * ratio
        available = [lane[cell] for lane in case.cues.values() if cell < len(lane) and lane[cell] is not None]
        fraction = available.count(1) / max(1, len(available))
        attack = 1 + spec["attack_gain"] * fraction
        quarter = 1 + spec["quarter_onset_gain"] * (frame % case.pulse.steps == 0)
        row = [attack if state % 2 else 1.0 for state in range(size)]
        row[3] *= quarter
        rows.append([weight if state in allowed else 0.0 for state, weight in enumerate(row)])
    return engine.packet([1.0] + [0.0] * (size - 1), transition, rows)


@dataclass
class TimingCase:
    prior: object
    prior_fit: list
    admission: tuple | None
    packet: dict | None
    sha256: str

    @property
    def models(self):
        return [self.packet] if self.packet is not None else []


def prepare_timing(case, return_stage, return_fit, timing_cues, specs):
    if case is not return_stage.plateau.case:
        raise ValueError("Return timing requires paired evidence")
    spec = specs["tempo_return_timing"]
    admission = packet = None
    if return_stage.excursion is not None:
        begin, end, rates = return_stage.excursion.admission
        lengths = {length * case.pulse.steps for order, length in timing_cues if order == rates}
        if len(lengths) == 1:
            length = lengths.pop()
            if length.denominator == 1 and 1 <= length < end - begin and length <= spec["maximum_excursion_pulses"]:
                dwell = int(length)
                admission = begin, end, rates, dwell
                packet = duration_packet(case, begin, end, dwell, spec)
    return TimingCase(return_stage, return_fit, admission, packet, spec["sha256"])


def finish_timing(stage, results):
    if len(results) != len(stage.models):
        raise ValueError("Wrong native result count for the return timing graph")
    observed, before, detail = finish_return(stage.prior, stage.prior_fit)
    if stage.admission is None:
        detail["timing"] = {"gnn_sha256": stage.sha256, "runs": [], "abstained": True}
        return observed, before, detail

    begin, end, rates, dwell = stage.admission
    posterior = results[0]["posterior"]
    error = posterior_check(stage.packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    lower, upper = begin, end - dwell
    first = next((i for i in range(lower, upper) if sum(posterior[i][2:]) >= .5), upper - 1)
    second = first + dwell
    case = stage.prior.plateau.case
    pulse = case.pulse
    duration = dwell / pulse.steps
    cuts = [pulse.tick(first), pulse.tick(second)]
    left, right = pulse.tick(begin), pulse.tick(end)
    tempomap = {e.tick: e.us_per_quarter for e in before.tempos if not left <= e.tick < right}
    tempomap[cuts[0]] = round(60_000_000 / rates[1])
    tempomap[cuts[1]] = case.tempo["truth"][end]
    events = []
    for tick, rate in sorted(tempomap.items()):
        if not events or events[-1].us_per_quarter != rate:
            events.append(Tempo(tick, rate))
    after = replace(before, tempos=tuple(events))
    detail["tempo"]["recovered"] = [e.us_per_quarter for e in engine.clock_series(events, pulse)]
    detail["tempo"]["recovered_events"] = [[e.tick, e.us_per_quarter] for e in events]
    detail["native_max_error"] = max(error, detail["native_max_error"])
    detail["timing"] = {"gnn_sha256": stage.sha256, "runs": [[begin, end]], "abstained": False,
                        "cut_frames": [first, second], "cut_ticks": cuts,
                        "rates_bpm": list(rates), "excursion_pulses": dwell,
                        "duration_quarters": duration, "native_max_error": error}
    trace = detail["matrix_trace"]
    labels = [f"Initial · {rates[0]:g} BPM",
              *(f"{rates[1]:g} BPM · {i + 1}/{dwell}" for i in range(dwell)),
              f"Returned · {rates[2]:g} BPM"]
    emitted = [[x / 2 for x in row] for row in stage.packet["likelihoods"]]
    trace.update(
        transition=stage.packet["transition"],
        emission=[[row, [1 - p for p in row]] for row in emitted],
        posterior=[[row[::2], row[1::2]] for row in posterior],
        rate_labels=labels,
        state_labels=[f"{label} · {regime}" for label in labels for regime in trace["regimes"]],
        change_probability=[sum(row[1::2]) for row in posterior],
        score_excursion_quarters=duration,
        summary=("The score supplies the interval between cuts in quarter notes. "
                 "RxInfer locates the onset inside the gap using the ordered duration states, "
                 "visible attacks and a soft quarter-grid preference."),
    )
    return observed, after, detail
