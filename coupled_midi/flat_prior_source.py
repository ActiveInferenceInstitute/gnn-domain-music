"""Edition-specific LilyPond playback-clock proof for sub-grid pickup works (Schumann Op. 48 No. 5)."""

from fractions import Fraction
from pathlib import Path
import re

from coupled_midi.beyond_eight_bar_source import BeyondEightBarCue, TEMPO_CMD, _dotted_duration, _line, _rate_bpm
from real_midi.study import sha


def _note_sum_with_carry(snippet, carry=None):
    cleaned = re.sub(r"\\once\s+\\override\s+[^#]+#'[a-zA-Z-]+\s*=\s*#[^\s]+", " ", snippet)
    cleaned = re.sub(r"\\(?:dynamicUp|voiceOne|voiceTwo|startTextSpan|stopTextSpan|p|f|mf|mp)\b", " ", cleaned)
    cleaned = re.sub(r"\\\(|\\\)|[~|\[\]]", " ", cleaned)
    total = Fraction(0)
    cur = carry
    for match in re.finditer(r"(?<![A-Za-z\\])(?:[a-g](?:es|is)?|r)[!?',]*(?:(64|32|16|8|4|2|1)(\.*))?(?![A-Za-z0-9])", cleaned):
        denom, dots = match.groups()
        if denom is not None:
            cur = _dotted_duration(denom, dots or "")
        elif cur is None:
            raise ValueError("Implicit note duration before explicit duration in pickup cut bar")
        total += cur
    return total, cur


def read_flat_prior_cue(path, expected_sha, record):
    """Verify Schumann Op. 48 No. 5 (`\\time 2/4`, `\\partial 16`, 19 checked bars, 3 cuts)."""
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher score SHA-256 digest changed")
    if record.get("source_proof") != "linear_bar_checks_with_pickup":
        raise ValueError(f"Unsupported flat-prior source proof: {record.get('source_proof')}")
    lines = path.read_text(encoding="utf-8").splitlines()

    meter_line = _line(lines, record["meter_source_line"])
    sig = re.search(r"\\time\s+(\d+)\s*/\s*(\d+)\b", meter_line)
    if sig is None or tuple(map(int, sig.groups())) != tuple(record["bar_meter"]):
        raise ValueError("Registered meter disagrees with publisher LilyPond source")
    meter = tuple(record["bar_meter"])
    bar_length = Fraction(4 * meter[0], meter[1])

    partial_line = _line(lines, record["partial_source_line"])
    pm = re.search(r"\\partial\s+(32|16|8|4|2|1)(\.*)", partial_line)
    if pm is None:
        raise ValueError("Expected literal \\partial directive")
    pickup = _dotted_duration(pm.group(1), pm.group(2))
    if pickup != Fraction(str(record["pickup_quarters"])):
        raise ValueError("Registered pickup disagrees with publisher \\partial directive")

    initial_bpm = _rate_bpm(_line(lines, record["initial_rate_source_line"]))
    voice_start = record["voice_start_line"]
    if not re.search(r"RightOne\s*=\s*\\relative", _line(lines, voice_start)):
        raise ValueError("Expected RightOne voice opener")

    bar_lines = record["bar_check_lines"]
    if len(bar_lines) != record["expected_full_bars"]:
        raise ValueError("Bar check line count disagrees with expected_full_bars")
    for ln in bar_lines:
        if "|" not in _line(lines, ln):
            raise ValueError(f"Expected LilyPond bar check '|' on line {ln}")

    bar_check_end = _line(lines, record["bar_number_check_line"])
    if f"\\barNumberCheck #{record['expected_bar_number_check']}" not in bar_check_end:
        raise ValueError("Expected matching \\barNumberCheck at end of voice")

    line_a = _line(lines, record["source_line"])
    line_b = _line(lines, record["second_cut_line"])
    m1 = list(TEMPO_CMD.finditer(line_a))
    m2 = list(TEMPO_CMD.finditer(line_b))
    if len(m1) != 1 or len(m2) != 2:
        raise ValueError("Expected 1 tempo directive on first cut line and 2 on second cut line")
    bpm1 = Fraction(4 * int(m1[0].group(2)), int(m1[0].group(1)))
    bpm2 = Fraction(4 * int(m2[0].group(2)), int(m2[0].group(1)))
    bpm3 = Fraction(4 * int(m2[1].group(2)), int(m2[1].group(1)))

    # Line 88 ends in eighth notes (`e![ d cis ais!]`), so `b\)` on line 90 carries eighth (1/2 q)
    prefix_dur, carry = _note_sum_with_carry(line_a[:m1[0].start()], carry=Fraction(1, 2))
    tail_a, carry = _note_sum_with_carry(line_a[m1[0].end():], carry=carry)
    head_b, carry = _note_sum_with_carry(line_b[:m2[0].start()], carry=carry)
    mid_b, carry = _note_sum_with_carry(line_b[m2[0].end():m2[1].start()], carry=carry)

    elapsed = pickup + len(bar_lines) * bar_length + prefix_dur
    dwell1 = tail_a + head_b
    dwell2 = mid_b
    rates = (initial_bpm, bpm1, bpm2, bpm3)
    dwells = (dwell1, dwell2)

    expected_rates = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    expected_dwells = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    if rates != expected_rates or dwells != expected_dwells:
        raise ValueError(f"Proof rates/dwells {rates}/{dwells} != registered {expected_rates}/{expected_dwells}")

    residues = {
        "phase_quarters": elapsed % 1,
        "bar_phase_quarters": elapsed % bar_length,
        "score_cycle_phase_quarters": elapsed % (2 * bar_length),
        "four_bar_phase_quarters": elapsed % (4 * bar_length),
        "eight_bar_phase_quarters": elapsed % (8 * bar_length),
        "sixteen_bar_phase_quarters": elapsed % (16 * bar_length),
    }
    for key, val in residues.items():
        if val != Fraction(str(record[key])):
            raise ValueError(f"Registered {key}={record[key]} != proof {val}")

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
