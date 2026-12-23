"""Verify the playback positions of the two enrolled publisher score paths."""

from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.bar_phase import BarCue
from coupled_midi.four_bar import FourBarCue
from coupled_midi.score_cycle import CycleCue
from coupled_midi.tempo_return_timing import blank, explicit_skip_duration
from real_midi.study import sha


TEMPO = re.compile(r'\\tempo\s+(?:"[^"\n]+"\s+)?(2|4|8)\s*=\s*(\d+)\b')
INSTRUMENT = re.compile(r'\s*([A-Za-z]+)\s*=\s*\\set\s+Staff\.midiInstrument\s*=\s*"[^"\n]+"\s*')


def score_line(lines, number):
    if type(number) is not int or not 1 <= number <= len(lines):
        raise ValueError("Publisher proof contains an invalid source line number")
    return lines[number - 1]


def rate(text):
    token = TEMPO.search(text)
    if token is None:
        raise ValueError("Expected a literal publisher tempo directive")
    return Fraction(4 * int(token[2]), int(token[1]))


def linear_bar_checks(lines, record, bar_length):
    """Count complete bar checks before an explicitly timed note and rest."""
    start = record["voice_start_line"]
    initial, first, second = record["source_tempo_command_lines"]
    meter = record["meter_source_line"]
    if (
        not re.fullmatch(r"\s*Melody\s*=\s*\\relative\s+[^{}\s]+\s*\{\s*", score_line(lines, start))
        or not start < initial < meter < first
        or second != first + 1
        or re.fullmatch(r"\s*}\s*\\Melody\s*", score_line(lines, record["midi_voice_source_line"])) is None
    ):
        raise ValueError("Expected a single constant-meter Melody voice in the publisher MIDI")
    if re.search(r"\\(?:partial|repeat|alternative|cadenzaOn|unfoldRepeats)\b", "\n".join(lines[start - 1:second])):
        raise ValueError("Bar-check proof requires a linear score without pickup or repeat")
    if record["bar_check_lines"] != list(range(meter + 1, first)):
        raise ValueError("Bar checks must include the complete span before the first cut")

    measures = [score_line(lines, number) for number in record["bar_check_lines"]]
    if any(re.fullmatch(r"[^|]+\|\s*", row) is None for row in measures):
        raise ValueError("Expected one complete LilyPond bar check per score row")
    cut = score_line(lines, first)
    token = TEMPO.search(cut)
    if token is None or record["source_line"] != first:
        raise ValueError("Expected the first tempo cut on its registered source line")
    note = re.fullmatch(r"\s*[a-g](?:es|is)?(2|4|8)\s*", cut[:token.start()])
    rest = re.fullmatch(r'\s*r(2|4|8)\^\\markup\s*\{\s*\\italic\s+"[^"]*"\s*\}\s*\|\s*', cut[token.end():])
    if note is None or rest is None or TEMPO.match(score_line(lines, second).lstrip()) is None:
        raise ValueError("Expected a literal note and rest around the bar's internal tempo cut")
    elapsed, dwell = (Fraction(4, int(span[1])) for span in (note, rest))
    if elapsed + dwell != bar_length:
        raise ValueError("The first tempo cut does not lie in a complete checked bar")
    rates = tuple(rate(score_line(lines, number)) for number in (initial, first, second))
    return len(measures) * bar_length + elapsed, (dwell,), rates


def macro_spacers(lines, record):
    """Sum explicit playback spacers, leaving only verified timing-neutral directives out."""
    start = record["voice_start_line"]
    first, second = record["source_tempo_command_lines"]
    end = record["source_end_line"]
    initial = record["initial_rate_source_line"]
    if (
        re.fullmatch(r"\s*meloDynMidi\s*=\s*\{\s*", score_line(lines, start)) is None
        or not start < first < second <= end < initial
        or re.fullmatch(r'\s*\\new Voice = "mel" << \\meloNoteMidi \\meloDynMidi >>\s*',
                        score_line(lines, record["midi_voice_source_line"])) is None
        or record["source_line"] != first
    ):
        raise ValueError("Expected the publisher's literal meloDynMidi playback voice")
    global_rate = re.search(r"tempoWholesPerMinute\s*=\s*#\(ly:make-moment\s+(\d+)\s+(\d+)\)",
                            score_line(lines, initial))
    if global_rate is None:
        raise ValueError("Expected the publisher's initial playback tempo")
    source_rates = [Fraction(4 * int(global_rate[1]), int(global_rate[2]))]

    instrument_names = []
    for number in record["instrument_directive_lines"]:
        definition = INSTRUMENT.fullmatch(score_line(lines, number))
        if definition is None or number >= start:
            raise ValueError("Expected an instrument-only directive defined before the playback voice")
        instrument_names.append(definition[1])
    prefix = "\n".join(lines[start:first - 1])
    for name in instrument_names:
        prefix = re.sub(r"\\" + re.escape(name) + r"\b", "", prefix)
    elapsed = explicit_skip_duration(prefix)

    controls = []
    for number, call in zip(record["tempo_definition_lines"], (first, second), strict=True):
        definition = re.fullmatch(
            r"\s*([A-Za-z]+)\s*=\s*\{\s*\\once\s+\\override\s+Score\.MetronomeMark\s+"
            r"#'transparent\s*=\s*##t\s+(\\tempo\s+[^{}]+)\}\s*", score_line(lines, number)
        )
        if definition is None or number >= start:
            raise ValueError("Expected a playback tempo macro with no score duration")
        source_rates.append(rate(definition[2]))
        command = re.match(r"\s*\\" + re.escape(definition[1]) + r"\b", score_line(lines, call))
        if command is None:
            raise ValueError("The selected source line does not invoke the declared tempo macro")
        controls.append(command)
    between = "\n".join([lines[first - 1][controls[0].end():], *lines[first:second - 1]])
    return elapsed, (explicit_skip_duration(between),), tuple(source_rates)


def publisher_sequence(path, expected_sha, record):
    """Return the validated four-bar cue and exact score-clock prefix duration."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher score digest changed")
    lines = re.sub(r"%\{.*?%\}|%[^\n]*", blank, path.read_text(), flags=re.S).splitlines()
    meter_row = score_line(lines, record["meter_source_line"])
    signature = re.search(r"\\time\s+(\d+)\s*/\s*(\d+)\b", meter_row)
    if signature is None or tuple(map(int, signature.groups())) != tuple(record["bar_meter"]):
        raise ValueError("Registered meter differs from the publisher source")
    meter = tuple(record["bar_meter"])
    if min(meter) <= 0 or record.get("preroll_source_line") is not None:
        raise ValueError("The enrolled publisher paths require a positive meter and no preroll")
    bar_length = Fraction(4 * meter[0], meter[1])

    if record["source_proof"] == "linear_bar_checks":
        elapsed, lengths, source_rates = linear_bar_checks(lines, record, bar_length)
    elif record["source_proof"] == "macro_spacers":
        elapsed, lengths, source_rates = macro_spacers(lines, record)
    else:
        raise ValueError("Unsupported eight-bar publisher proof")

    rates = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    expected_rates = tuple(Fraction(str(x)) for x in record["source_rates_bpm"])
    expected_lengths = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if (
        not rates or min(rates) <= 0 or any(a == b for a, b in zip(rates, rates[1:]))
        or rates != expected_rates or rates != source_rates or lengths != expected_lengths
        or any(length <= 0 for length in lengths)
    ):
        raise ValueError("Declared ordered tempo evidence differs from the publisher playback proof")

    fields = ("phase_quarters", "bar_phase_quarters", "score_cycle_phase_quarters", "four_bar_phase_quarters")
    expected = tuple(Fraction(str(record[key])) for key in fields)
    residues = tuple(elapsed % period for period in (1, bar_length, 2 * bar_length, 4 * bar_length))
    if residues != expected:
        raise ValueError("Declared phase residues differ from the publisher playback proof")
    quarter, bar_phase, cycle_phase, four_bar_phase = residues
    bar = BarCue((tuple(map(float, rates)), lengths, quarter), meter, bar_length, bar_phase)
    cycle = CycleCue(bar, 2 * bar_length, cycle_phase)
    return FourBarCue(cycle, 4 * bar_length, four_bar_phase), elapsed
