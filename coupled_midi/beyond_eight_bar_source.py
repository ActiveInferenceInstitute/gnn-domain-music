"""Edition-specific LilyPond playback-clock proofs for the beyond-eight-bar corpus."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re

from real_midi.study import sha

TEMPO_CMD = re.compile(r'\\tempo\s+(?:"[^"\n]*"\s+)?(2|4|8)\s*=\s*(\d+)\b')
SKIP_TOKEN = re.compile(r'\bs(1|2|4|8|16|32|64)(\.*)(?:\*(\d+)(?:/(\d+))?)?(?![A-Za-z0-9])')
NOTE_DUR = re.compile(r'(?:1|2|4|8|16|32|64)(\.*)')


def _blank(match):
    return re.sub(r"[^\n]", " ", match.group(0))


def _line(lines, number):
    if type(number) is not int or not 1 <= number <= len(lines):
        raise ValueError(f"Invalid publisher source line number: {number}")
    return lines[number - 1]


def _rate_bpm(text):
    match = TEMPO_CMD.search(text)
    if match is None:
        raise ValueError("Expected a literal LilyPond \\tempo directive")
    return Fraction(4 * int(match.group(2)), int(match.group(1)))


def _dotted_duration(denom_str, dots_str):
    base = Fraction(4, int(denom_str))
    total = base
    step = base / 2
    for _ in dots_str:
        total += step
        step /= 2
    return total


def _lily_skip_sum_with_carry(text):
    """Sum LilyPond spacer tokens `s` carrying forward the previous explicit duration."""
    cleaned = re.sub(r'\\markup\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', ' ', text)
    cleaned = re.sub(r'\\(?:mf|mp|ff|fff|pp|ppp|pppp|dim|cresc|f|p)\b', ' ', cleaned)
    cleaned = re.sub(r'\\[<>\(\)!]|[\^_]', ' ', cleaned)
    cleaned = re.sub(r'\b[a-zA-Z]*\\set\b[^\n]*', ' ', cleaned)
    cleaned = re.sub(r'\\override\b[^\n]*', ' ', cleaned)
    cleaned = re.sub(r'\\bar\s*"[^"]*"', ' ', cleaned)
    total = Fraction(0)
    current = None
    for match in re.finditer(r'(?<![A-Za-z\\])s(?:(1|2|4|8|16|32|64)(\.*)(?:\*(\d+)(?:/(\d+))?)?)?(?![A-Za-z0-9])', cleaned):
        denom, dots, mul, div = match.groups()
        if denom is not None:
            current = _dotted_duration(denom, dots or "")
        elif current is None:
            raise ValueError("Implicit spacer duration before any explicit duration")
        factor = Fraction(int(mul), int(div)) if mul is not None and div is not None else (
            Fraction(int(mul)) if mul is not None else Fraction(1)
        )
        total += current * factor
    return total


def _takt_marker_bar_count(lines, record, bar_length):
    """Verify Bach BWV 651: `s1 * 3` + 101 bars + literal partial bar before first cut."""
    start = record["voice_start_line"]
    first = record["source_line"]
    initial_line = record["initial_rate_source_line"]
    global_rate = re.search(r"tempoWholesPerMinute\s*=\s*#\(ly:make-moment\s+(\d+)\s+(\d+)\)",
                            _line(lines, initial_line))
    if global_rate is None:
        raise ValueError("Expected initial tempoWholesPerMinute in publisher \\midi block")
    initial_bpm = Fraction(4 * int(global_rate.group(1)), int(global_rate.group(2)))
    if not re.search(r"sopran\s*=\s*\{", _line(lines, start)):
        raise ValueError("Expected sopran voice opener in BWV 651 source proof")
    if re.search(r"\\(?:partial|repeat|alternative|cadenzaOn|unfoldRepeats)\b", "\n".join(lines[start - 1:first])):
        raise ValueError("BWV 651 proof requires a linear constant-meter voice")

    s1_line = _line(lines, record["rest_multiplier_line"])
    s1_match = re.fullmatch(r"\s*s1\s*\*\s*(\d+)\s*", s1_line)
    if s1_match is None:
        raise ValueError("Expected leading `s1 * N` rest block")
    leading_bars = int(s1_match.group(1))

    takt_lines = record["takt_marker_lines"]
    for idx, line_no in enumerate(takt_lines, start=1):
        expected_bar = idx * 10
        if not re.search(rf"%%\s*Takt\s+{expected_bar}\b", _line(lines, line_no)):
            raise ValueError(f"Expected %% Takt {expected_bar} marker on line {line_no}")

    body_lines = record["music_bar_lines"]
    if len(body_lines) != record["expected_full_bars"] - leading_bars:
        raise ValueError("Music bar line count disagrees with expected full bars")
    last_bar_line = body_lines[-1]
    if _rate_bpm(_line(lines, last_bar_line)) != initial_bpm:
        raise ValueError("Confirming \\tempo before first cut disagrees with initial MIDI tempo")

    cut_text = _line(lines, first)
    matches = list(TEMPO_CMD.finditer(cut_text))
    if len(matches) < 2:
        raise ValueError("Expected ordered tempo directives inside the BWV 651 cut bar")
    cut1, cut2 = matches[0], matches[1]
    bpm1 = Fraction(4 * int(cut1.group(2)), int(cut1.group(1)))
    bpm2 = Fraction(4 * int(cut2.group(2)), int(cut2.group(1)))

    # Parse prefix notes with LilyPond duration carry (`e4~ e16 c` = 1 + 1/4 + 1/4 = 3/2 q)
    def _note_sum(snippet, carry=None):
        cleaned = re.sub(r"\\once\s+\\override\s+[^#]+#'[a-zA-Z-]+\s*=\s*#[^\s]+", " ", snippet)
        cleaned = re.sub(r"\\hals(?:up|down)\b", " ", cleaned)
        total = Fraction(0)
        cur = carry
        for match in re.finditer(r"(?<![A-Za-z\\])(?:[a-g](?:es|is)?|r)(?:(1|2|4|8|16|32|64)(\.*))?(?![A-Za-z0-9])", cleaned):
            denom, dots = match.groups()
            if denom is not None:
                cur = _dotted_duration(denom, dots or "")
            elif cur is None:
                raise ValueError("Implicit note duration before any explicit duration in BWV 651 cut bar")
            total += cur
        return total, cur

    elapsed_in_bar, carry = _note_sum(cut_text[:cut1.start()])
    dwell, _ = _note_sum(cut_text[cut1.end():cut2.start()], carry=carry)
    if elapsed_in_bar <= 0 or dwell <= 0:
        raise ValueError("Expected literal positive note durations around the BWV 651 tempo cuts")
    elapsed = (leading_bars + len(body_lines)) * bar_length + elapsed_in_bar
    return elapsed, (dwell,), (initial_bpm, bpm1, bpm2)


def _repeat_unfold_bars(lines, record, bar_length):
    """Verify Bach BWV 847: bar markers %5..%30 + explicit tempo commands."""
    start = record["voice_start_line"]
    t_initial_line = record["initial_rate_source_line"]
    t0, t1, t2 = record["source_tempo_command_lines"]
    if not re.search(r"right\s*=\s*\{", _line(lines, start)):
        raise ValueError("Expected right voice opener in BWV 847 source proof")
    midi_line = _line(lines, t_initial_line)
    if "\\midi" not in midi_line:
        raise ValueError("Expected \\midi tempo block in BWV 847 source proof")
    _ = _rate_bpm(midi_line)  # validates literal syntax

    for bar_num, line_no in record["bar_marker_lines"].items():
        if not re.fullmatch(rf"\s*%\s*{bar_num}\s*", _line(lines, int(line_no))):
            raise ValueError(f"Expected bar marker %{bar_num} on line {line_no}")

    bpm0, bpm1, bpm2 = (_rate_bpm(_line(lines, n)) for n in (t0, t1, t2))
    if t1 != record["source_line"]:
        raise ValueError("First tempo cut disagrees with registered source_line")
    bars_to_cut1 = record["bars_before_first_cut"]
    dwell_bars = record["dwell_bars"]
    if bars_to_cut1 <= 0 or dwell_bars != [1]:
        raise ValueError("Unexpected BWV 847 bar counts")
    elapsed = bars_to_cut1 * bar_length
    dwells = tuple(Fraction(b) * bar_length for b in dwell_bars)
    return elapsed, dwells, (bpm0, bpm1, bpm2)


def _midi_dynamics_pickup(lines, record, bar_length):
    """Verify Chopin Op. 28 No. 4: \\time 2/2, \\partial 4 pickup, literal MIDIdynamikR spacers."""
    partial_line = _line(lines, record["partial_source_line"])
    partial_match = re.search(r"\\partial\s+(1|2|4|8)(\.*)", partial_line)
    if partial_match is None:
        raise ValueError("Expected literal \\partial pickup directive")
    pickup = _dotted_duration(partial_match.group(1), partial_match.group(2))
    if pickup != Fraction(str(record["pickup_quarters"])):
        raise ValueError("Pickup duration differs from publisher source")

    start = record["voice_start_line"]
    end = record["source_end_line"]
    initial_line = record["initial_rate_source_line"]
    if not re.search(r"MIDIdynamikR\s*=", _line(lines, start)):
        raise ValueError("Expected MIDIdynamikR voice opener")
    global_rate = re.search(r"tempoWholesPerMinute\s*=\s*#\(ly:make-moment\s+(\d+)\s+(\d+)\)",
                            _line(lines, initial_line))
    if global_rate is None:
        raise ValueError("Expected initial tempoWholesPerMinute setting")
    initial_bpm = Fraction(4 * int(global_rate.group(1)), int(global_rate.group(2)))

    voice = "\n".join(lines[start:end])
    # Collect all tempo directives in order with their character offsets
    tokens = [(m, Fraction(4 * int(m.group(2)), int(m.group(1)))) for m in TEMPO_CMD.finditer(voice)]
    target_indices = record["tempo_token_indices"]
    if len(target_indices) < 2:
        raise ValueError("Need at least two tempo cut indices in MIDIdynamikR")
    selected = [tokens[i] for i in target_indices]
    first_match = selected[0][0]
    first_line = start + 1 + voice.count("\n", 0, first_match.start())
    if first_line != record["source_line"]:
        raise ValueError(f"First tempo directive line {first_line} != registered {record['source_line']}")
    elapsed = _lily_skip_sum_with_carry(voice[:first_match.start()])
    # Check preceding tempo before first cut
    if target_indices[0] == 0:
        prev_bpm = initial_bpm
    else:
        prev_bpm = tokens[target_indices[0] - 1][1]
    rates = (prev_bpm, *(bpm for _, bpm in selected))
    # Dwells between consecutive selected tempo commands (must carry duration from before first_match)
    dwells = []
    # Find the last explicit spacer duration before each slice start so carry works across \tempo tokens
    for (m_a, _), (m_b, _) in zip(selected, selected[1:], strict=False):
        prefix_clean = re.sub(r'\\markup\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', ' ', voice[:m_a.end()])
        prev_durs = re.findall(r'(?<![A-Za-z\\])s(1|2|4|8|16|32|64)(\.*)', prefix_clean)
        segment = voice[m_a.end():m_b.start()]
        # If segment begins with an implicit `s`, prepend the carried duration token
        if re.search(r'(?<![A-Za-z\\])s(?![1-9A-Za-z0-9])', segment):
            if not prev_durs:
                raise ValueError("Cannot resolve carried spacer duration")
            d, dots = prev_durs[-1]
            # Replace only leading implicit s before any explicit duration
            segment = f"s{d}{dots} " + segment[segment.index("s") + 1:] if re.match(r'^[^s]*\bs(?![1-9A-Za-z0-9])', segment) else segment
            # Better: sum over full carried prefix minus prefix alone
            elapsed_a = _lily_skip_sum_with_carry(voice[:m_a.end()])
            elapsed_b = _lily_skip_sum_with_carry(voice[:m_b.start()])
            dwells.append(elapsed_b - elapsed_a)
        else:
            dwells.append(_lily_skip_sum_with_carry(segment))
    return elapsed, tuple(dwells), rates


@dataclass(frozen=True)
class BeyondEightBarCue:
    meter: tuple
    bar_length: Fraction
    rates_bpm: tuple
    dwell_quarters: tuple
    elapsed_quarters: Fraction
    quarter_phase: Fraction
    bar_phase: Fraction
    two_bar_phase: Fraction
    four_bar_phase: Fraction
    eight_bar_phase: Fraction
    sixteen_bar_phase: Fraction
    pickup_quarters: Fraction = Fraction(0)


def read_beyond_eight_bar_cue(path, expected_sha, record):
    """Verify publisher score SHA-256, meter, clock proof, and nested phase residues."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher score SHA-256 digest changed")
    raw = path.read_text(encoding="utf-8")
    raw_lines = raw.splitlines()
    nocom_lines = re.sub(r"%\{.*?%\}|%[^\n]*", _blank, raw, flags=re.S).splitlines()

    meter_line = _line(nocom_lines, record["meter_source_line"])
    sig = re.search(r"\\time\s+(\d+)\s*/\s*(\d+)\b", meter_line)
    if sig is None or tuple(map(int, sig.groups())) != tuple(record["bar_meter"]):
        raise ValueError("Registered meter disagrees with publisher LilyPond source")
    meter = tuple(record["bar_meter"])
    if min(meter) <= 0:
        raise ValueError("Meter must be positive")
    bar_length = Fraction(4 * meter[0], meter[1])

    proof_kind = record["source_proof"]
    if proof_kind == "takt_marker_bar_count":
        elapsed, dwells, rates = _takt_marker_bar_count(raw_lines, record, bar_length)
    elif proof_kind == "repeat_unfold_bars":
        elapsed, dwells, rates = _repeat_unfold_bars(raw_lines, record, bar_length)
    elif proof_kind == "midi_dynamics_pickup":
        elapsed, dwells, rates = _midi_dynamics_pickup(nocom_lines, record, bar_length)
    else:
        raise ValueError(f"Unsupported source proof kind: {proof_kind}")

    expected_rates = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    expected_dwells = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if rates != expected_rates or dwells != expected_dwells:
        raise ValueError(
            f"Proof rates/dwells {rates}/{dwells} disagree with registered {expected_rates}/{expected_dwells}"
        )

    residues = {
        "phase_quarters": elapsed % 1,
        "bar_phase_quarters": elapsed % bar_length,
        "score_cycle_phase_quarters": elapsed % (2 * bar_length),
        "four_bar_phase_quarters": elapsed % (4 * bar_length),
        "eight_bar_phase_quarters": elapsed % (8 * bar_length),
        "sixteen_bar_phase_quarters": elapsed % (16 * bar_length),
    }
    for key, value in residues.items():
        if value != Fraction(str(record[key])):
            raise ValueError(f"Registered {key}={record[key]} disagrees with proof value {value}")

    pickup = Fraction(str(record.get("pickup_quarters", 0)))
    return BeyondEightBarCue(
        meter=meter,
        bar_length=bar_length,
        rates_bpm=tuple(float(x) for x in rates),
        dwell_quarters=dwells,
        elapsed_quarters=elapsed,
        quarter_phase=residues["phase_quarters"],
        bar_phase=residues["bar_phase_quarters"],
        two_bar_phase=residues["score_cycle_phase_quarters"],
        four_bar_phase=residues["four_bar_phase_quarters"],
        eight_bar_phase=residues["eight_bar_phase_quarters"],
        sixteen_bar_phase=residues["sixteen_bar_phase_quarters"],
        pickup_quarters=pickup,
    )
