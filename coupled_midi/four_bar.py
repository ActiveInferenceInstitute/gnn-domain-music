"""Add a verified four-bar residue to the inherited two-bar native chain."""
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.bar_phase import BarCue, strip_tempo, voice_body
from coupled_midi.score_cycle import CycleCue, CycleStage, finish_cycle_sequence, load_cycle_model, prepare_cycle_sequence
from coupled_midi.score_cycle import read_cycle_sequence
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau import MACRO
from coupled_midi.tempo_return_phase import PARTIAL, checked_preroll, tempo_value
from coupled_midi.tempo_return_timing import TEMPO_TOKEN, blank, explicit_skip_duration
from real_midi import engine
from real_midi.study import sha
from run import assignments, read_sections

CONNECTIONS = ["state>state", "state>rate", "dwell>state", "cycle_phase>state",
               "four_bar_phase>state", "four_bar_period>state", "state>cut"]
EQUATIONS = [
    "state[1] ~ Categorical(initial_steady_prior)",
    "state[t] ~ DiscreteTransition(state[t-1], ordered_dwell_transition)",
    "likelihood[t] = two_bar_likelihood[t] * four_bar_entry_support[t]",
    "onset = first_posterior_median(first_crossing_probability)",
    "cut[i] = onset + prefix_sum(dwell)[i]",
]


def load_four_bar_model(directory=HERE / "models"):
    sections, digest = read_sections(directory / "four_bar.gnn.md")
    if (sections["GNNSection"] != ["FourBarTempoSequence"] or sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["Connections"] != CONNECTIONS or sections["Equations"] != EQUATIONS
            or assignments(sections["InitialParameterization"]) != {"four_bar_period_bars": 4}):
        raise ValueError("Unsupported four-bar graph")
    return {"cycle": load_cycle_model(directory), "period_bars": 4, "sha256": digest}


@dataclass(frozen=True)
class FourBarCue:
    cycle: CycleCue
    period: Fraction
    residue: Fraction


def scaled_skips(text):
    """Sum literal spacer durations with explicit, brace-delimited tuplet scaling."""
    group = re.compile(r"\\times\s+(\d+)\s*/\s*(\d+)\s*\{")
    match = group.search(text)
    if match is None:
        return explicit_skip_duration(text)
    nesting = 1
    stop = match.end()
    while stop < len(text) and nesting:
        nesting += (text[stop] == "{") - (text[stop] == "}")
        stop += 1
    if nesting:
        raise ValueError("Unclosed tuplet in publisher spacer proof")
    ratio = Fraction(*map(int, match.groups()))
    return (explicit_skip_duration(text[:match.start()])
            + ratio * scaled_skips(text[match.end():stop - 1])
            + scaled_skips(text[stop:]))


def extended_proof(path, expected_sha, record):
    """Verify a numbered-bar proof or an explicit tuplet-spacer proof."""
    if sha(path) != expected_sha:
        raise ValueError("Publisher four-bar source changed")
    raw = path.read_text()
    lines = raw.splitlines(keepends=True)
    timing = re.search(r"\\time\s+(\d+)\s*/\s*(\d+)", lines[record["meter_source_line"] - 1])
    if timing is None or tuple(map(int, timing.groups())) != tuple(record["bar_meter"]):
        raise ValueError("Registered meter disagrees with the publisher notation")
    meter = tuple(map(int, timing.groups()))
    bar_length = Fraction(4 * meter[0], meter[1])
    rates = tuple(Fraction(str(x)) for x in record["source_rates_bpm"])
    midi = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    lengths = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if rates != midi or len(rates) < 3 or len(lengths) != len(rates) - 2 or min(lengths) <= 0:
        raise ValueError("Extended proofs require identical positive source and MIDI rate cues")

    if record["source_proof"] == "numbered_bars":
        numbers = record["source_tempo_command_lines"]
        start = record["voice_start_line"]
        if not (len(numbers) == len(rates) and start < numbers[0]
                and list(numbers) == sorted(set(numbers)) and numbers[1] == record["source_line"]
                and re.match(r"[ \t]*[A-Za-z][A-Za-z0-9]*\s*=.*\{", lines[start - 1])):
            raise ValueError("Invalid numbered-bar voice cue")
        for n, bpm in zip(numbers, rates, strict=True):
            token = TEMPO_TOKEN.search(lines[n - 1])
            if token is None or tempo_value(token, {}) != bpm:
                raise ValueError("Numbered-bar tempo directive disagrees with the score")
        prefix = "".join(lines[start - 1:numbers[-1] - 1])
        text = re.sub(r"%[^\n]*", "", prefix)
        if (len(re.findall(r"\\time\b", text)) != 1
                or re.search(r"\\(?:partial|repeat|alternative|cadenzaOn|unfoldRepeats)\b", text)):
            raise ValueError("Numbered-bar proof requires a linear constant-meter voice")
        no_music_prefix = "".join(lines[start:numbers[0] - 1])
        no_music_prefix = re.sub(r"\\stdOpts\b|\\time\s+\d+\s*/\s*\d+|%[^\n]*", "", no_music_prefix)
        if no_music_prefix.strip():
            raise ValueError("Initial tempo must precede the first numbered bar")
        bar_ids = [int(k) for k in re.findall(r"\|\s*%\s*(\d+)[ \t]*$", prefix, flags=re.M)]
        if bar_ids != list(range(1, len(bar_ids) + 1)):
            raise ValueError("Numbered-bar checks must be consecutive and begin with bar 1")
        counts = [len(re.findall(r"\|\s*%\s*(\d+)[ \t]*$", "".join(lines[start - 1:n - 1]), flags=re.M))
                  for n in numbers]
        if tuple((b-a)*bar_length for a,b in zip(counts[1:],counts[2:])) != lengths:
            raise ValueError("Registered dwell durations disagree with numbered score bars")
        total = counts[1] * bar_length + checked_preroll(raw.splitlines(), record)
    else:
        score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, raw, flags=re.S)
        plain = score.splitlines(keepends=True)
        start, target = record["voice_start_line"], record["source_line"]
        opener = re.fullmatch(r"\s*dynMidiPiano\s*=\s*\{\s*", plain[start - 1])
        if opener is None or not start < target <= record["source_end_line"]:
            raise ValueError("Expected a literal publisher MIDI dynamics voice")
        global_rate = re.search(r"tempoWholesPerMinute\s*=\s*#\(ly:make-moment\s+(\d+)\s+(\d+)\)",
                                plain[record["initial_rate_source_line"] - 1])
        if global_rate is None or Fraction(4 * int(global_rate[1]), int(global_rate[2])) != rates[0]:
            raise ValueError("Initial tempo differs from the publisher MIDI setting")
        voice = "".join(plain[start - 1:record["source_end_line"]])[opener.end():]
        controls = [(m, v) for m in TEMPO_TOKEN.finditer(voice) if (v := tempo_value(m, {})) is not None]
        cues = controls[:len(rates) - 1]
        if tuple(value for _, value in cues) != rates[1:]:
            raise ValueError("Tempo evidence differs from the publisher MIDI voice")
        cuts = [token for token, _ in cues]
        if start + voice.count("\n", 0, cuts[0].start()) + 1 != target:
            raise ValueError("Tempo directive is not on the registered source line")
        if tuple(scaled_skips(voice[a.end():b.start()]) for a, b in zip(cuts, cuts[1:])) != lengths:
            raise ValueError("Registered dwell lengths differ from the publisher tuplets")
        total = checked_preroll(score.splitlines(), record) + scaled_skips(voice[:cuts[0].start()])
    expected = tuple(Fraction(str(record[k])) for k in
                     ("phase_quarters", "bar_phase_quarters", "score_cycle_phase_quarters", "four_bar_phase_quarters"))
    residues = tuple(total % period for period in (1, bar_length, 2 * bar_length, 4 * bar_length))
    if residues != expected:
        raise ValueError("Registered phases disagree with the publisher playback proof")
    quarter, bar_phase, cycle, phase = residues
    bar = BarCue((tuple(map(float, midi)), lengths, quarter), meter, bar_length, bar_phase)
    return FourBarCue(CycleCue(bar, 2 * bar_length, cycle), 4 * bar_length, phase)


def read_four_bar_sequence(path, expected_sha, record):
    """Check the same literal playback proof before retaining the extended residue."""
    path = Path(path)
    if record.get("source_proof") in ("numbered_bars", "tuplet_spacers"):
        return extended_proof(path, expected_sha, record)
    cycle = read_cycle_sequence(path, expected_sha, record)
    score = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S)
    lines = score.splitlines(keepends=True)
    macros = {name: Fraction(4 * int(rate), int(unit)) for name, unit, rate in MACRO.findall(score)}
    _, start, voice = voice_body(score, lines, record["voice_start_line"])
    rate = Fraction(str(record["source_rates_bpm"][1]))
    candidates = [m for m in TEMPO_TOKEN.finditer(voice)
                  if tempo_value(m, macros) == rate
                  and score.count("\n", 0, start + m.start()) + 1 == record["source_line"]]
    if len(candidates) != 1:
        raise ValueError("Expected one tempo entry in the validated publisher voice")
    prefix = [voice_body(score, lines, i)[2] for i in record.get("prefix_voice_start_lines", [])]
    prefix.append(voice[:candidates[0].start()])
    length = checked_preroll(score.splitlines(), record)
    length += sum(explicit_skip_duration(strip_tempo(PARTIAL.sub("", part), macros)) for part in prefix)
    period = 2 * cycle.period
    phase = length % period
    if phase != Fraction(str(record["four_bar_phase_quarters"])) or phase % cycle.period != cycle.residue:
        raise ValueError("Registered four-bar residue disagrees with the verified publisher sequence")
    return FourBarCue(cycle, period, phase)


@dataclass
class FourBarStage(CycleStage):
    cycle_starts: list
    four_bar_applied: bool
    four_bar_period: Fraction
    four_bar_residue: Fraction
    four_bar_local_residue: Fraction
    four_bar_sha256: str


def prepare_four_bar_sequence(case, cue, spec, use_four_bar, *, excerpt_start_tick):
    baseline = prepare_cycle_sequence(case, cue.cycle, spec["cycle"], True, excerpt_start_tick=excerpt_start_tick)
    steps = case.pulse.steps
    local = (cue.residue - Fraction(excerpt_start_tick, case.score.ppq)) % cue.period
    period = cue.period * steps
    prior_period = cue.cycle.period * steps
    cycle_starts = [t for t in baseline.bar_starts if t % prior_period == baseline.cycle_local_residue * steps]
    compatible = [t for t in cycle_starts if t % period == local * steps]
    a, b = baseline.gap
    meter = case.meter
    meter_agrees = all(meter["visible"][i] and tuple(meter["truth"][i]) == cue.cycle.bar.meter for i in (a - 2, a - 1, b))
    applied = (use_four_bar and period.denominator == 1 and meter_agrees
               and cue.period == spec["period_bars"] * cue.cycle.bar.cycle
               and baseline.supported_starts == cycle_starts and 0 < len(compatible) < len(cycle_starts))
    if applied:
        original = baseline.packet
        rows = [[0 if state == 3 and t not in compatible else weight for state, weight in enumerate(row)]
                for t, row in enumerate(original["likelihoods"])]
        packet = engine.packet(original["prior"], original["transition"], rows)
        baseline = replace(baseline, packet=packet, supported_starts=compatible)
    return FourBarStage(**vars(baseline), cycle_starts=cycle_starts, four_bar_applied=applied,
                        four_bar_period=cue.period, four_bar_residue=cue.residue,
                        four_bar_local_residue=local, four_bar_sha256=spec["sha256"])


def finish_four_bar_sequence(stage, results, observed, before, detail):
    observed, after, result = finish_cycle_sequence(stage, results, observed, before, detail)
    result["sequence"].update(cycle_starts=stage.cycle_starts, four_bar_applied=stage.four_bar_applied,
                              four_bar_gnn_sha256=stage.four_bar_sha256)
    if stage.four_bar_applied:
        phase, length = float(stage.four_bar_residue), float(stage.four_bar_period)
        result["sequence"].update(score_four_bar_phase_quarters=phase, score_four_bar_length_quarters=length,
                                  local_four_bar_phase_quarters=float(stage.four_bar_local_residue))
        result["matrix_trace"].update(
            score_four_bar_phase_quarters=phase, score_four_bar_length_quarters=length,
            summary=("Four-bar score support distinguishes two-bar aliases. Both native arms share the transition, "
                     "ordered tempo durations, note and meter evidence."),
        )
    return observed, after, result
