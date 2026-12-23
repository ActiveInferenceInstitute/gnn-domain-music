"""Proof extension I: promote Schubert D. 828 with exact publisher-MIDI clock.

The parent registry (`real_midi/meter_change_proofs/registry.json`), parent
proof engine and parent source measurer remain byte-identical and frozen. This
extension adds a separate, hash-pinned proof registry that promotes the
tracked additional entry `schubert-d828` (PID 1549) while leaving all eight
still-unsupported screening entries unpromoted.

It also records deterministic parser probes for the four Chopin Op. 25/2
editions. Those probes show that all linear voices parse exactly to 277
quarters under the extended grammar, but the publisher MIDI tempo event for
`\\tempo 2=10` is scheduled at a grace-note offset (268.578125q) that differs
from the source-modeled position (806/3q = 268.666667q) by more than the
0.06q cross-check tolerance; those entries therefore remain blocked.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from coupled_midi.meter_change_proofs import verify_registry as verify_parent_registry
from coupled_midi.meter_change_source import line_span, literal_line, verify_sha
from coupled_midi.meter_change_source_ext import measure_voice


def _frac(text):
    return Fraction(str(text))


def _check_expected(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: proof {actual} != registered {expected}")


def _active_text(text):
    return re.sub(r'%\{.*?%\}|%[^\n]*', '', text, flags=re.S)


def _read_lines(path, record):
    verify_sha(path, record["source_sha256"])
    return Path(path).read_text(encoding="utf-8").splitlines()


def verify_d828(path, record):
    """Verify the constant-12/8 macro/tremolo proof for Schubert D. 828."""
    lines = _read_lines(path, record)
    source = Path(path).read_text(encoding="utf-8")
    active = _active_text(source)

    checks = (
        ("include_line", r'\\include\s+"italiano\.ly"', "Italian note-name include"),
        ("tempo_macro_lines", None, None),
        ("time_line", r"TIME\s*=\s*\{\s*\\time\s+12/8\s*\}", "TIME macro 12/8"),
        ("silence_line", r"SILENCE\s*=\s*\{\s*\\TIME\s+\\partial\s+2\.\s*s2\.\s*\}", "SILENCE pickup macro"),
    )
    for key, pattern, label in checks:
        if key == "tempo_macro_lines":
            base_line, final_line = record[key]
            if not re.search(r"TEMPOBASE\s*=\s*\\tempo\s+4=120", literal_line(lines, base_line)):
                raise ValueError("Missing TEMPOBASE = tempo 4=120")
            if not re.search(r"TEMPOFIN\s*=\s*\\tempo\s+4=90", literal_line(lines, final_line)):
                raise ValueError("Missing TEMPOFIN = tempo 4=90")
        elif not re.search(pattern, literal_line(lines, record[key])):
            raise ValueError(f"Missing literal {label}")

    base_call, final_call = record["tempo_call_lines"]
    if not re.search(r"\\TEMPOBASE\b", literal_line(lines, base_call)):
        raise ValueError("Missing TEMPOBASE call")
    if not re.search(r"\\TEMPOFIN\b", literal_line(lines, final_call)):
        raise ValueError("Missing TEMPOFIN call")

    for number in record["silence_use_lines"]:
        row = literal_line(lines, number)
        if not re.search(r"\\SILENCE\b", row) or not re.search(r"\\dynMidiPiano\b", row):
            raise ValueError(f"MIDI score staff line {number} lacks SILENCE/dynMidiPiano")
        if "\\new Staff" not in row:
            raise ValueError(f"MIDI score staff line {number} is not a staff declaration")

    block_start, block_end = record["midi_block_lines"]
    block = line_span(lines, block_start, block_end)
    if not re.search(r"\\midi\s*\{", block) or re.search(r"\\tempo\b", block):
        raise ValueError("Expected empty tempo midi block (default 4=60 initial rate)")

    time_hits = re.findall(r"\\time\s+(\d+)\s*/\s*(\d+)", active)
    if time_hits != [("12", "8")]:
        raise ValueError(f"Expected exactly one 12/8 time directive, got {time_hits}")
    partial_hits = re.findall(r"\\partial\s+(\S+)", active)
    if partial_hits != ["2."]:
        raise ValueError(f"Expected exactly one partial 2. directive, got {partial_hits}")
    tempo_hits = re.findall(r"\\tempo\s+(\d+)\s*=\s*(\d+)", active)
    if tempo_hits != [("4", "120"), ("4", "90")]:
        raise ValueError(f"Expected only the two tempo macro definitions, got {tempo_hits}")
    if len(re.findall(r"\\repeat\s+tremolo\b", active)) != 165:
        raise ValueError("Expected 165 repeat-tremolo blocks")
    if re.search(r"\\repeat\s+(?!tremolo\b)", active):
        raise ValueError("Unexpected non-tremolo repeat in D. 828 source")

    measured = {}
    for name, span in record["voice_spans"].items():
        if not re.match(rf"^{re.escape(name)}\s*=", literal_line(lines, span[0])):
            raise ValueError(f"Voice span start mismatch for {name}")
        if literal_line(lines, span[1]).strip() != "}":
            raise ValueError(f"Voice span end mismatch for {name}")
        measured[name] = measure_voice(line_span(lines, *span))["quarters"]
    measured["SILENCE"] = measure_voice(literal_line(lines, record["silence_line"]))["quarters"]

    silence = measured["SILENCE"]
    dyn_total = measured["dynMidiPiano"]
    dyn_prefix = measure_voice(line_span(lines, *record["dyn_pre_final_span"]))["quarters"]
    body_values = [measured[name] for name in ("chant", "pianoHaut", "pianoBas", "dynMidiPiano")]
    if len(set(body_values)) != 1:
        raise ValueError(f"Body voices disagree: {measured}")
    body = body_values[0]
    total = silence + body
    elapsed = silence
    dwell = dyn_prefix
    return_pos = elapsed + dwell
    meter = tuple(record["expected"]["meter"])
    bar_length = Fraction(4 * meter[0], meter[1])
    if body % bar_length != 0 or dwell % bar_length != 0:
        raise ValueError("Body or tempo cut is not on a whole 12/8 bar boundary")
    body_bars = int(body / bar_length)
    cut_bars = int(dwell / bar_length)
    final_bars = int((body - dwell) / bar_length)
    expected = record["expected"]
    _check_expected(body, _frac(expected["body_quarters"]), "D828 body quarters")
    _check_expected(elapsed, _frac(expected["elapsed_quarters"]), "D828 silence quarters")
    _check_expected((dwell,), tuple(_frac(x) for x in expected["dwell_quarters"]), "D828 dwell")
    _check_expected(total, _frac(expected["total_quarters"]), "D828 total")
    _check_expected(body_bars, int(expected["body_bars"]), "D828 body bars")
    _check_expected(cut_bars, int(expected["cut_body_bars"]), "D828 cut bars")
    _check_expected(final_bars, int(expected["final_regime_bars"]), "D828 final bars")
    _check_expected(dyn_prefix, _frac(expected["dyn_pre_final_quarters"]), "D828 dyn prefix")
    _check_expected(
        {name: str(value) for name, value in measured.items()},
        expected["voice_quarters"],
        "D828 voice quarters",
    )
    rates = (Fraction(60), Fraction(120), Fraction(90))
    _check_expected(rates, tuple(_frac(x) for x in expected["rates_bpm"]), "D828 rates")
    _check_expected(
        (elapsed, return_pos),
        tuple(_frac(x) for x in expected["cut_quarters"]),
        "D828 cut positions",
    )
    return {
        "work_id": record["work_id"],
        "mutopia_pid": record["mutopia_pid"],
        "verified": True,
        "proof_kind": record["proof_kind"],
        "elapsed_quarters": str(elapsed),
        "dwell_quarters": [str(dwell)],
        "rates_bpm": [float(x) for x in rates],
        "cut_quarters": [str(elapsed), str(return_pos)],
        "total_quarters": str(total),
        "initial_rate_bpm": 60.0,
        "tempo_events": [
            {"line": base_call, "position_quarters": str(elapsed), "bpm": 120},
            {"line": final_call, "position_quarters": str(return_pos), "bpm": 90},
        ],
        "meter_timeline": [{"position_quarters": "0", "meter": list(meter)}],
        "bar_checks_verified": {
            "constant_meter_directives": len(time_hits),
            "body_full_12_8_bars": body_bars,
            "tempo_change_bar_indices": [0, cut_bars],
            "final_regime_bars": final_bars,
            "silence_pickup_quarters": str(silence),
            "voice_totals_whole_bars": len(body_values),
        },
        "voice_quarters": {name: str(value) for name, value in measured.items()},
        "repeat_tremolo_blocks": 165,
    }


def verify_extension_registry(registry_path, sources_dir, parent_registry_path=None):
    """Verify unchanged parent registry plus extension entries."""
    registry_path = Path(registry_path)
    sources_dir = Path(sources_dir)
    registry = json.loads(registry_path.read_bytes())
    if registry.get("schema") != "gnn-domain-music/meter-change-proof-extension-registry-v1":
        raise ValueError("Unsupported extension registry schema")
    parent_meta = registry["parent_registry"]
    if parent_registry_path is None:
        parent_registry_path = registry_path.parents[2] / parent_meta["path"]
    parent_registry_path = Path(parent_registry_path)
    verify_sha(parent_registry_path, parent_meta["sha256"])
    parent_receipts = verify_parent_registry(parent_registry_path, parent_registry_path.parent)
    parent_verified = sum(1 for row in parent_receipts if row["verified"])
    parent_blocked = len(parent_receipts) - parent_verified
    _check_expected(parent_verified, int(parent_meta["verified_entry_count"]), "parent verified count")
    _check_expected(parent_blocked, int(parent_meta["still_unsupported_entry_count"]), "parent blocked count")
    extension_receipts = []
    for entry in registry["extension_entries"]:
        if entry["proof_status"] != "verified_meter_change_proof_extension":
            raise ValueError(f"Unsupported extension proof status: {entry['proof_status']}")
        record = entry["proof_record"]
        if record["proof_kind"] != "meter_constant_tremolo_macro_silence":
            raise ValueError(f"Unsupported extension proof kind: {record['proof_kind']}")
        source = sources_dir / entry["source_file"]
        result = verify_d828(source, record)
        extension_receipts.append({
            "work_id": entry["work_id"],
            "mutopia_pid": entry["mutopia_pid"],
            "proof_status": entry["proof_status"],
            "verified": True,
            **result,
        })
    extension_verified = sum(1 for row in extension_receipts if row["verified"])
    return {
        "schema": "gnn-domain-music/meter-change-proof-extension-verification-v1",
        "parent": {
            "registry": parent_meta["path"],
            "sha256": parent_meta["sha256"],
            "verified_entry_count": parent_verified,
            "still_unsupported_entry_count": parent_blocked,
            "receipts": parent_receipts,
        },
        "extension": {
            "registry": registry_path.name,
            "sha256": _sha_file(registry_path),
            "entries_total": len(registry["extension_entries"]),
            "verified_entry_count": extension_verified,
            "receipts": extension_receipts,
        },
        "screening_entry_count": 12,
        "screening_verified_entry_count": parent_verified,
        "screening_blocked_entry_count": parent_blocked,
        "additional_tracked_verified_entry_count": extension_verified,
        "additional_tracked_blocked_entry_count": len(registry["extension_entries"]) - extension_verified,
        "total_verified_entry_count": parent_verified + extension_verified,
    }


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe_chopin_25_2(source_path, record):
    """Source-side parser probe for a blocked Chopin Op. 25/2 edition."""
    lines = _read_lines(source_path, record)
    quarters = {}
    for name, span in record["macro_spans"].items():
        if span is None:
            if name not in record.get("absent_macros", []):
                raise ValueError(f"Unexpected missing macro span {name}")
            continue
        if not re.match(rf"^{re.escape(name)}\s*=", literal_line(lines, span[0])):
            raise ValueError(f"Macro span start mismatch for {name}")
        quarters[name] = measure_voice(line_span(lines, *span))["quarters"]
    expected_quarters = _frac(record["expected_quarters"])
    _check_expected(set(quarters.values()), {expected_quarters}, "Chopin voice totals")

    tempo_by_line = {int(line): int(half) for line, half in record["tempo_lines"]}
    start, end = record["macro_spans"]["rechts"]
    marked = []
    for number in range(start, end + 1):
        row = lines[number - 1]
        if number in tempo_by_line:
            marked.append("|")
        else:
            marked.append(row)
    measured = measure_voice("\n".join(marked))
    positions = measured["bar_positions"]
    if len(positions) != len(tempo_by_line):
        raise ValueError("Chopin tempo marker count mismatch")
    active_rechts = _active_text(line_span(lines, start, end))
    if len(re.findall(r"\\tempo\s+2\s*=\s*\d+", active_rechts)) != len(tempo_by_line):
        raise ValueError("Unexpected active Chopin tempo directive")
    midi_tempos = [
        (number, row)
        for number, row in enumerate(lines, 1)
        if re.search(r"\\tempo\s+2\s*=\s*112", _active_text(row))
    ]
    if len(midi_tempos) != 1 or start <= midi_tempos[0][0] <= end:
        raise ValueError("Expected exactly one MIDI-block initial tempo 2=112 outside rechts")
    events = []
    for (line, half), position in zip(record["tempo_lines"], positions, strict=True):
        events.append({
            "line": int(line),
            "half_bpm": int(half),
            "quarter_bpm": 2 * int(half),
            "position_quarters": str(position),
        })
    expected_events = record["expected_source_tempo_events"]
    if len(events) != len(expected_events):
        raise ValueError("Chopin expected tempo event length mismatch")
    for got, want in zip(events, expected_events, strict=True):
        if (got["line"] != int(want["line"])
                or got["quarter_bpm"] != int(want["quarter_bpm"])
                or _frac(got["position_quarters"]) != _frac(want["position_quarters"])):
            raise ValueError(f"Chopin tempo event mismatch: {got} != {want}")
    return {
        "work_id": record["work_id"],
        "mutopia_pid": record["mutopia_pid"],
        "source_file": record["source_file"],
        "source_sha256": record["source_sha256"],
        "publisher_midi_file": record["publisher_midi_file"],
        "publisher_midi_sha256": record["publisher_midi_sha256"],
        "verified": False,
        "proof_status": "still_unsupported_no_registered_proof",
        "diagnostic_outcome": record["diagnostic_outcome"],
        "blocker": record["blocker"],
        "voice_quarters": {name: str(value) for name, value in quarters.items()},
        "absent_macros": list(record.get("absent_macros", [])),
        "initial_midi_tempo_line": midi_tempos[0][0],
        "initial_quarter_bpm": 224,
        "source_tempo_events": events,
    }


def probe_registry(registry_path, sources_dir):
    registry = json.loads(Path(registry_path).read_bytes())
    return [probe_chopin_25_2(Path(sources_dir) / row["source_file"], row)
            for row in registry.get("diagnostic_probes", [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--parent-registry", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--diagnostics-receipt", type=Path)
    args = parser.parse_args()
    receipt = verify_extension_registry(args.registry, args.sources, args.parent_registry)
    text = json.dumps(receipt, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(text)
    if args.diagnostics_receipt:
        diagnostics = {
            "schema": "gnn-domain-music/meter-change-proof-extension-parser-diagnostics-v1",
            "extension_registry_sha256": _sha_file(args.registry),
            "probes": probe_registry(args.registry, args.sources),
        }
        args.diagnostics_receipt.write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
