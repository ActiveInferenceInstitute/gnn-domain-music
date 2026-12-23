"""Edition-specific meter-change-aware LilyPond playback-clock proofs.

Each verified work locks its source SHA-256 and literal source lines/spans,
measures durations with `meter_change_source.measure_voice`, validates bar
lengths against the declared meter timeline, and records ordered rates,
durations and cut positions. Works without a proof carry an explicit blocker;
no unsupported entry is silently promoted.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

from coupled_midi.meter_change_source import (
    line_span, literal_line, measure_voice, verify_sha,
)


def _frac(text):
    return Fraction(str(text))


def _tempo_bpm(unit, value):
    return Fraction(4 * int(value), int(unit))


def _check_expected(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: proof {actual} != registered {expected}")


def _read_lines(path, record):
    verify_sha(path, record["source_sha256"])
    return Path(path).read_text(encoding="utf-8").splitlines()


def verify_grieg(path, record):
    lines = _read_lines(path, record)
    upper_line = literal_line(lines, record["upper_voice_line"])
    if not re.search(r"upper\s*=\s*\\relative", upper_line):
        raise ValueError("Expected upper voice declaration")
    if not re.search(r"upperrepeated\s*=\s*\\relative", literal_line(lines, record["upperrepeated_decl_line"])):
        raise ValueError("Expected upperrepeated declaration")
    _check_expected(literal_line(lines, record["upperrepeated_call_line"]).strip(), "\\upperrepeated", "repeat call")
    for key, expected_pattern in (
        ("upperrepeated_decl_line", r"upperrepeated\s*=\s*\\relative"),
        ("time_4_4_line", r"\\time\s+4/4"),
    ):
        if not re.search(expected_pattern, literal_line(lines, record[key])):
            raise ValueError(f"Missing literal pattern on line {key}")
    if not re.search(r"\\time\s+2/4", literal_line(lines, record["time_change_line"])):
        raise ValueError("Missing 2/4 meter change line")
    if not re.search(r"\\time\s+4/4", literal_line(lines, record["return_time_line"])):
        raise ValueError("Missing return 4/4 meter change line")
    if not re.search(r"\\tempo\s+4\s*=\s*90", literal_line(lines, record["first_cut_tempo_line"])):
        raise ValueError("Missing first cut tempo 4=90")
    if not re.search(r"\\tempo\s+4\s*=\s*120", literal_line(lines, record["return_tempo_line"])):
        raise ValueError("Missing return tempo 4=120")
    if not re.search(r"\\midi\s*\{", literal_line(lines, record["midi_block_line"])):
        raise ValueError("Missing midi block line")
    midi_tempo = literal_line(lines, record["midi_tempo_line"])
    if not re.search(r"\\tempo\s+4\s*=\s*120", midi_tempo):
        raise ValueError("Missing initial midi tempo 4=120")
    # No other tempo directives in the linear upper voice before the return.
    for number in range(1, len(lines) + 1):
        if number in (record["first_cut_tempo_line"], record["return_tempo_line"], record["midi_tempo_line"]):
            continue
        if re.search(r"\\tempo\b", re.sub(r"%[^\n]*", "", lines[number - 1])):
            raise ValueError(f"Unexpected extra tempo directive on line {number}")
    for number in range(record["time_change_line"] + 1, record["return_time_line"]):
        if re.search(r"\\time\s+\d+\s*/\s*\d+", re.sub(r"%[^\n]*", "", lines[number - 1])):
            raise ValueError(f"Unexpected meter change inside dwell on line {number}")

    rest_a = measure_voice(literal_line(lines, record["pre_rest1_line"]), strip_outer_declaration=False)
    rest_b = measure_voice(literal_line(lines, record["pre_rest2_line"]), strip_outer_declaration=False)
    if rest_a["quarters"] != 1 or rest_b["quarters"] != 1:
        raise ValueError("Expected quarter-note pickup rests around upperrepeated")
    repeated = measure_voice(line_span(lines, *record["upperrepeated_span"]))
    dwell_span = measure_voice(line_span(lines, *record["dwell_span"]))
    elapsed = rest_a["quarters"] + repeated["quarters"] + rest_b["quarters"]
    dwell = dwell_span["quarters"]
    # Meter-change-aware bar checks: 4/4 opening bars align after 1q anacrusis; dwell is 2/4 bars.
    if any((position + 1) % 4 != 0 for position in repeated["bar_positions"]):
        raise ValueError("4/4 bar check failed across upperrepeated after anacrusis")
    if any(position % 2 != 0 for position in dwell_span["bar_positions"]):
        raise ValueError("2/4 bar check failed inside troldhaugen dwell")
    if elapsed % 4 != 0 or dwell % 2 != 0:
        raise ValueError("Clock totals do not align to declared meters")
    expected = record["expected"]
    _check_expected(elapsed, _frac(expected["elapsed_quarters"]), "Grieg elapsed")
    _check_expected((dwell,), tuple(_frac(x) for x in expected["dwell_quarters"]), "Grieg dwell")
    _check_expected((Fraction(120), Fraction(90), Fraction(120)), tuple(_frac(x) for x in expected["rates_bpm"]), "Grieg rates")
    return {
        "work_id": record["work_id"], "proof_kind": "meter_change_linear_repeat_unfold",
        "verified": True, "elapsed_quarters": str(elapsed), "dwell_quarters": [str(dwell)],
        "rates_bpm": [float(x) for x in (120, 90, 120)],
        "cut_quarters": [str(elapsed), str(elapsed + dwell)],
        "meter_timeline": [
            {"position_quarters": "0", "meter": [4, 4]},
            {"position_quarters": str(elapsed), "meter": [2, 4]},
            {"position_quarters": str(elapsed + dwell), "meter": [4, 4]},
        ],
        "bar_checks_verified": {
            "upperrepeated_4_4_bars": len(repeated["bar_positions"]),
            "dwell_2_4_bars": len(dwell_span["bar_positions"]),
        },
    }


def verify_naujalis(path, record):
    lines = _read_lines(path, record)
    global_line = literal_line(lines, record["global_line"])
    if not re.search(r"\\time\s+4/4", global_line) or not re.search(r"\\partial\s+2\b", global_line):
        raise ValueError("Expected global 4/4 and \\partial 2 pickup")
    voice_start = literal_line(lines, record["voice_span"][0])
    if not re.match(r"\s*sopNotes\s*=\s*\{", voice_start):
        raise ValueError("Expected sopNotes opener")
    if literal_line(lines, record["voice_span"][1]).strip() != "}":
        raise ValueError("Expected sopNotes closer")
    tempo_rates = []
    for line_no, numerator, denominator in zip(
        record["tempo_lines"], (70, 100, 70), (4, 4, 4), strict=True
    ):
        row = literal_line(lines, line_no)
        pattern = rf"\\set\s+Score\.tempoWholesPerMinute\s*=\s*#\(ly:make-moment\s+{numerator}\s+{denominator}\)"
        if not re.search(pattern, row):
            raise ValueError(f"Missing tempo make-moment {numerator}/{denominator} on line {line_no}")
        tempo_rates.append(Fraction(4 * numerator, denominator))
    # Meter timeline by splitting line 71 at each \time directive.
    meter_line_no = record["meter_line"]
    meter_row = re.sub(r"%[^\n]*", "", literal_line(lines, meter_line_no))
    directives = list(re.finditer(r"\\time\s+(\d+)\s*/\s*(\d+)", meter_row))
    if len(directives) != 3:
        raise ValueError("Expected three meter directives on registered meter line")
    pieces = re.split(r"\\time\s+\d+\s*/\s*\d+", meter_row)
    if pieces[0].strip():
        raise ValueError("Expected meter line to begin with a meter directive")
    before_meter = measure_voice(line_span(lines, record["voice_span"][0], meter_line_no - 1))["quarters"]
    timeline = [{"position_quarters": "0", "meter": [4, 4]}]
    position = before_meter
    meters = [tuple(map(int, m.groups())) for m in directives]
    for idx, meter in enumerate(meters):
        timeline.append({"position_quarters": str(position), "meter": list(meter)})
        segment = measure_voice(pieces[idx + 1], strip_outer_declaration=False)
        bar_length = Fraction(4 * meter[0], meter[1])
        if segment["quarters"] % bar_length != 0:
            raise ValueError(f"Meter segment {idx} does not sum to whole bars of {meter}")
        if any(p % bar_length != 0 for p in segment["bar_positions"]):
            raise ValueError(f"Meter segment {idx} bar checks do not align to {meter}")
        position += segment["quarters"]
    second_meter_line_no = record["second_meter_line"]
    second_row = re.sub(r"%[^\n]*", "", literal_line(lines, second_meter_line_no))
    second_match = re.search(r"\\time\s+4/4", second_row)
    if second_match is None or second_row[:second_match.start()].strip():
        raise ValueError("Expected 4/4 meter change at start of second meter line")
    if position != measure_voice(line_span(lines, record["voice_span"][0], second_meter_line_no - 1))["quarters"]:
        raise ValueError("Meter timeline disagrees with measured span before second meter line")
    for number in range(meter_line_no + 1, record["voice_span"][1] + 1):
        if number == second_meter_line_no:
            continue
        if re.search(r"\\time\s+\d+\s*/\s*\d+", re.sub(r"%[^\n]*", "", lines[number - 1])):
            raise ValueError(f"Unexpected extra meter change on line {number}")
    timeline.append({"position_quarters": str(position), "meter": [4, 4]})
    # Measure cut and total positions
    elapsed = measure_voice(line_span(lines, record["voice_span"][0], record["tempo_lines"][1] - 1))["quarters"]
    return_pos = measure_voice(line_span(lines, record["voice_span"][0], record["tempo_lines"][2]))["quarters"]
    total = measure_voice(line_span(lines, *record["voice_span"]))["quarters"]
    dwell = return_pos - elapsed
    # Bar alignment of opening 4/4 with 2q pickup: 78 = 2 + 19*4
    prefix_bars = measure_voice(line_span(lines, record["voice_span"][0], meter_line_no - 1))["bar_positions"]
    if not prefix_bars or prefix_bars[0] != 2 or any((p - 2) % 4 != 0 for p in prefix_bars):
        raise ValueError("Naujalis opening 4/4 bar checks with \\partial 2 pickup failed")
    expected = record["expected"]
    _check_expected(elapsed, _frac(expected["elapsed_quarters"]), "Naujalis elapsed")
    _check_expected((dwell,), tuple(_frac(x) for x in expected["dwell_quarters"]), "Naujalis dwell")
    _check_expected(tuple(tempo_rates), tuple(_frac(x) for x in expected["rates_bpm"]), "Naujalis rates")
    _check_expected(total, _frac(expected["total_quarters"]), "Naujalis total")
    _check_expected(
        [(item["position_quarters"], item["meter"]) for item in timeline],
        [(str(_frac(pos)), list(m)) for pos, m in record["expected"]["meter_timeline"]],
        "Naujalis meter timeline",
    )
    return {
        "work_id": record["work_id"], "proof_kind": "meter_change_partial_make_moment",
        "verified": True, "elapsed_quarters": str(elapsed), "dwell_quarters": [str(dwell)],
        "rates_bpm": [float(x) for x in tempo_rates],
        "cut_quarters": [str(elapsed), str(return_pos)],
        "total_quarters": str(total),
        "meter_timeline": timeline,
        "bar_checks_verified": {"opening_4_4_bars": len(prefix_bars)},
    }


def verify_d210(path, record):
    lines = _read_lines(path, record)
    macro_lines = record["tempo_macro_lines"]
    if "TEMPOBASE" not in literal_line(lines, macro_lines[0]) or "\\tempo 8=60" not in literal_line(lines, macro_lines[0]):
        raise ValueError("Missing TEMPOBASE = \\tempo 8=60")
    if "TEMPOFIN" not in literal_line(lines, macro_lines[1]) or "\\tempo 8=30" not in literal_line(lines, macro_lines[1]):
        raise ValueError("Missing TEMPOFIN = \\tempo 8=30")
    if not re.search(r"\\time\s+2/4", literal_line(lines, record["time_line"])):
        raise ValueError("Missing global 2/4 meter")
    if "\\TEMPOBASE" not in literal_line(lines, record["tempo_call_lines"][0]):
        raise ValueError("Missing TEMPOBASE call")
    second_call = literal_line(lines, record["tempo_call_lines"][1])
    if "\\TEMPOFIN" not in second_call or "s2" not in second_call:
        raise ValueError("Missing TEMPOFIN call with s2 spacer")
    silence = literal_line(lines, record["silence_line"])
    if "SILENCE" not in silence or "s2" not in silence:
        raise ValueError("Missing SILENCE s2 definition")
    if "\\SILENCE" not in literal_line(lines, record["midi_use_line"]):
        raise ValueError("Missing SILENCE use in midi score")
    midi_line = literal_line(lines, record["midi_block_line"])
    if "\\midi" not in midi_line or re.search(r"\\tempo", midi_line):
        raise ValueError("Expected empty \\midi block (default 4=60 initial rate)")
    # Only one \time directive in the whole source
    time_hits = [i for i, line in enumerate(lines, 1) if re.search(r"\\time\s+\d+\s*/\s*\d+", re.sub(r"%[^\n]*", "", line))]
    if len(time_hits) != 1:
        raise ValueError("Expected exactly one constant meter directive")
    silence_quarters = measure_voice("s2", strip_outer_declaration=False)["quarters"]
    prefix = measure_voice(line_span(lines, *record["prefix_span"]))["quarters"]
    dyn_total = measure_voice(line_span(lines, *record["voice_span"]))["quarters"]
    if prefix + 2 != dyn_total:
        raise ValueError("Dynamics prefix + final s2 disagrees with whole voice span")
    elapsed = silence_quarters
    return_pos = silence_quarters + prefix
    dwell = prefix
    rates = (Fraction(60), _tempo_bpm(8, 60), _tempo_bpm(8, 30))
    expected = record["expected"]
    _check_expected(elapsed, _frac(expected["elapsed_quarters"]), "D210 elapsed")
    _check_expected((dwell,), tuple(_frac(x) for x in expected["dwell_quarters"]), "D210 dwell")
    _check_expected(rates, tuple(_frac(x) for x in expected["rates_bpm"]), "D210 rates")
    return {
        "work_id": record["work_id"], "proof_kind": "meter_constant_macro_silence",
        "verified": True, "elapsed_quarters": str(elapsed), "dwell_quarters": [str(dwell)],
        "rates_bpm": [float(x) for x in rates],
        "cut_quarters": [str(elapsed), str(return_pos)],
        "total_quarters": str(silence_quarters + dyn_total),
        "meter_timeline": [{"position_quarters": "0", "meter": [2, 4]}],
        "bar_checks_verified": {"constant_meter_directives": len(time_hits)},
    }


def _find_brace_span(lines, name):
    pattern = re.compile(rf"^{re.escape(name)}\s*=")
    for idx, line in enumerate(lines, 1):
        if pattern.match(line):
            depth = 0
            started = False
            for end in range(idx, len(lines) + 1):
                cleaned = re.sub(r"%[^\n]*", "", lines[end - 1])
                for char in cleaned:
                    if char == "{":
                        depth += 1
                        started = True
                    elif char == "}":
                        depth -= 1
                        if started and depth == 0:
                            return [idx, end]
            raise ValueError(f"Unbalanced music macro {name}")
    raise ValueError(f"Missing macro {name}")


def verify_carcassi(path, record):
    lines = _read_lines(path, record)
    prelude_durations = {}
    prelude_checks = {}
    for item in record["preludes"]:
        name = item["name"]
        for voice in ("upper", "lower"):
            macro = f"{voice}{name}"
            span = _find_brace_span(lines, macro)
            _check_expected(span, item[f"{voice}_span"], f"{macro} span")
            measured = measure_voice(line_span(lines, *span))
            if voice == "upper":
                upper_duration = measured["quarters"]
                upper_bars = measured["bar_positions"]
            else:
                if measured["quarters"] != upper_duration:
                    raise ValueError(f"Carcassi prelude {name}: upper/lower durations differ")
        block_span = _find_brace_span(lines, f"prelude{name}")
        block_text = re.sub(r"%[^\n]*", "", line_span(lines, *block_span))
        times = re.findall(r"\\time\s+(\d+)\s*/\s*(\d+)", block_text)
        if len(times) > 1 or (times and tuple(map(int, times[0])) != tuple(item["meter"])):
            raise ValueError(f"Carcassi prelude {name}: meter mismatch")
        if not times and list(item["meter"]) != [4, 4]:
            raise ValueError(f"Carcassi prelude {name}: non-default meter not declared in source")
        bar_length = Fraction(4 * item["meter"][0], item["meter"][1])
        if upper_duration % bar_length != 0:
            raise ValueError(f"Carcassi prelude {name}: duration not whole bars")
        if len(upper_bars) != int(upper_duration / bar_length):
            raise ValueError(f"Carcassi prelude {name}: bar count mismatch")
        if any(p % bar_length != 0 for p in upper_bars):
            raise ValueError(f"Carcassi prelude {name}: bar check misaligned with {item['meter']}")
        prelude_durations[name] = upper_duration
        prelude_checks[name] = {"duration_quarters": str(upper_duration), "meter": item["meter"], "bars": len(upper_bars)}

    block_start, block_end = record["music_block_span"]
    position = Fraction(0)
    events = []
    bpm_for_line = {item["line"]: item["bpm"] for item in record["expected_tempo_events"]}
    for number in range(block_start, block_end + 1):
        row = re.sub(r"%[^\n]*", "", lines[number - 1]).strip()
        if not row:
            continue
        tempo_match = re.search(r"\\tempo\s+4\s*=\s*(\d+)", row)
        if tempo_match:
            if number not in bpm_for_line or int(tempo_match.group(1)) != bpm_for_line[number]:
                raise ValueError(f"Unexpected Carcassi tempo line {number}")
            events.append({"line": number, "position_quarters": str(position), "bpm": int(tempo_match.group(1))})
            continue
        prelude_match = re.search(r"\\(prelude[A-Za-z]+)", row)
        if prelude_match:
            name = prelude_match.group(1).removeprefix("prelude")
            if name not in prelude_durations:
                raise ValueError(f"Unknown prelude macro {name}")
            position += prelude_durations[name]
            continue
        if re.fullmatch(r"s(?:1|2|4|8|16|32|64)(\.*)", row):
            position += measure_voice(row, strip_outer_declaration=False)["quarters"]
            continue
        if row in ("{", "}", "\\score {", "\\midi {", "\\transposition c"):
            continue
        raise ValueError(f"Unrecognized Carcassi midi-score line {number}: {row}")
    expected_events = record["expected_tempo_events"]
    if len(events) != len(expected_events):
        raise ValueError("Carcassi tempo event count mismatch")
    for got, want in zip(events, expected_events, strict=True):
        if got["line"] != want["line"] or got["bpm"] != want["bpm"] or _frac(got["position_quarters"]) != _frac(want["position_quarters"]):
            raise ValueError(f"Carcassi tempo event mismatch: {got} != {want}")
    return {
        "work_id": record["work_id"], "proof_kind": "meter_change_macro_concat_16_preludes",
        "verified": True, "total_quarters": str(position),
        "tempo_events": events, "preludes": prelude_checks,
    }


VERIFIERS = {
    "meter_change_linear_repeat_unfold": verify_grieg,
    "meter_change_partial_make_moment": verify_naujalis,
    "meter_constant_macro_silence": verify_d210,
    "meter_change_macro_concat_16_preludes": verify_carcassi,
}


def verify_entry(source_path, entry):
    if entry["proof_status"] != "verified_meter_change_proof":
        return {
            "work_id": entry["work_id"], "mutopia_pid": entry["mutopia_pid"],
            "proof_status": entry["proof_status"], "verified": False, "blocker": entry.get("blocker"),
        }
    proof_kind = entry["proof_record"]["proof_kind"]
    if proof_kind not in VERIFIERS:
        raise ValueError(f"Unsupported proof kind {proof_kind}")
    result = VERIFIERS[proof_kind](source_path, entry["proof_record"])
    return {
        "work_id": entry["work_id"], "mutopia_pid": entry["mutopia_pid"],
        "proof_status": entry["proof_status"], "verified": True, **result,
    }


def verify_registry(registry_path, sources_dir):
    registry = json.loads(Path(registry_path).read_bytes())
    receipts = []
    for entry in registry["entries"]:
        if entry["proof_status"] == "verified_meter_change_proof":
            source = Path(sources_dir) / entry["source_file"]
            result = verify_entry(source, entry)
        else:
            result = verify_entry(None, entry)
        receipts.append(result)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipts = verify_registry(args.registry, args.sources)
    text = json.dumps({"verified": sum(1 for r in receipts if r["verified"]), "receipts": receipts}, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
