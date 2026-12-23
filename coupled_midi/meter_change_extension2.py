"""Proof extension II: verify all four Chopin Op. 25/2 editions.

Additive on top of the frozen parent registry and proof extension I. LilyPond
MIDI output gives each grace note a length of one quarter of its actual
notated duration (LilyPond Notation Reference, Grace notes). The tempo
directive 2=10 immediately precedes grace es inside the single enclosing
times 2/3 block; the carried eighth-note grace has actual duration 1/3q, so
its MIDI length and performed advance offset are 1/12q. The performed event
position is 806/3 - 1/12 = 3223/12q, matching publisher MIDI 268.578125q
within 0.005208q (inside the 0.06q tolerance). All other tempo marks are at
direct notated positions.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from coupled_midi.meter_change_extension import (
    verify_extension_registry as verify_extension_i,
)
from coupled_midi.meter_change_proofs import verify_registry as verify_parent_registry
from coupled_midi.meter_change_source import line_span, literal_line, verify_sha
from coupled_midi.meter_change_source_ext import TOKEN, clean_voice_text, measure_voice

BS = chr(92)


def _frac(text):
    return Fraction(str(text))


def _check_expected(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: proof {actual} != registered {expected}")


def _active_text(text):
    pattern = "%" + BS + "{.*?%" + BS + "}|%[^" + BS + "n]*"
    return re.sub(pattern, "", text, flags=re.S)


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_lines(path, record):
    verify_sha(path, record["source_sha256"])
    return Path(path).read_text(encoding="utf-8").splitlines()


def _note_tokens(text):
    cleaned = clean_voice_text(text)
    return [m.group(0) for m in TOKEN.finditer(cleaned)
            if m.group("note") or m.group("chord")]


def _explicit_durations(text):
    cleaned = clean_voice_text(text)
    return [m.group("cdur") or m.group("ndur") for m in TOKEN.finditer(cleaned)
            if m.group("cdur") or m.group("ndur")]


def verify_chopin_edition(path, record):
    """Verify one edition's constant-meter, grace-aware publisher MIDI clock."""
    lines = _read_lines(path, record)
    source = Path(path).read_text(encoding="utf-8")
    active = _active_text(source)

    global_span = record["global_span"]
    if not re.match("^global" + BS + "s*=", literal_line(lines, global_span[0])):
        raise ValueError("Global span start mismatch")
    if literal_line(lines, global_span[1]).strip() != "}":
        raise ValueError("Global span end mismatch")
    gl = record["global_lines"]
    if not re.search(BS + BS + "time" + BS + "s+2/2", literal_line(lines, gl["time_line"])):
        raise ValueError("Missing 2/2 time directive")
    if not re.search(BS + BS + "partial" + BS + "s+4" + BS + "b", literal_line(lines, gl["partial_line"])):
        raise ValueError("Missing partial 4 pickup")
    if not re.search("(^|" + BS + "s)s4(" + BS + "s|$)", re.sub("%[^" + BS + "n]*", "", literal_line(lines, gl["pickup_line"]))):
        raise ValueError("Missing s4 pickup spacer")
    if not re.search("s1" + BS + "*69" + BS + "b", re.sub("%[^" + BS + "n]*", "", literal_line(lines, gl["body_bars_line"]))):
        raise ValueError("Missing s1*69 global body")

    time_hits = re.findall(BS + BS + "time" + BS + "s+(2)/(2)" + BS + "b", active)
    if time_hits != [("2", "2")]:
        raise ValueError(f"Expected exactly one 2/2 time directive, got {time_hits}")
    partial_hits = re.findall(BS + BS + "partial" + BS + "s+4" + BS + "b", active)
    if len(partial_hits) != 1:
        raise ValueError(f"Expected exactly one partial 4, got {len(partial_hits)}")
    total_expected = _frac(record["expected"]["total_quarters"])
    pickup_expected = _frac(record["expected"]["pickup_quarters"])
    full_bars_expected = int(record["expected"]["full_bars"])
    meter = (2, 2)
    bar_length = Fraction(4 * meter[0], meter[1])
    if (total_expected - pickup_expected) % bar_length != 0:
        raise ValueError("Total minus pickup is not whole 2/2 bars")
    full_bars = int((total_expected - pickup_expected) / bar_length)
    _check_expected(full_bars, full_bars_expected, "Chopin full bars")

    measured = {}
    for name, span in record["macro_spans"].items():
        if span is None:
            if name not in record["absent_macros"]:
                raise ValueError(f"Unexpected absent macro {name}")
            continue
        if not re.match("^" + re.escape(name) + BS + "s*=", literal_line(lines, span[0])):
            raise ValueError(f"Macro span start mismatch: {name}")
        if literal_line(lines, span[1]).strip() != "}":
            raise ValueError(f"Macro span end mismatch: {name}")
        measured[name] = measure_voice(line_span(lines, *span))["quarters"]
    _check_expected(measured["global"], total_expected, "Chopin global quarters")
    _check_expected(set(measured.values()), {total_expected}, "Chopin voice totals")
    _check_expected({name: str(v) for name, v in measured.items()},
                    record["expected"]["voice_quarters"], "Chopin voice table")

    times = record["times_event"]
    rechts_start, rechts_end = record["macro_spans"]["rechts"]
    times_rows = [no for no in range(rechts_start, rechts_end + 1)
                  if re.search(BS + BS + "times" + BS + "s+" + BS + "d+" + BS + "s*/" + BS + "s*" + BS + "d+" + BS + "s*" + BS + "{",
                               re.sub("%[^" + BS + "n]*", "", lines[no - 1]))]
    _check_expected(times_rows, [times["line"]], "Chopin times rows")
    if not re.search(BS + BS + "times" + BS + "s+2/3" + BS + "s*" + BS + "{",
                     re.sub("%[^" + BS + "n]*", "", literal_line(lines, times["line"]))):
        raise ValueError("Expected single times 2/3 block")

    tempo_by_line = {}
    for no in range(rechts_start, rechts_end + 1):
        cleaned = re.sub("%[^" + BS + "n]*", "", lines[no - 1])
        m = re.search(BS + BS + "tempo" + BS + "s+2" + BS + "s*=" + BS + "s*(" + BS + "d+)", cleaned)
        if m:
            tempo_by_line[no] = int(m.group(1))
    expected_tempo = {int(a): int(b) for a, b in record["tempo_lines"]}
    _check_expected(tempo_by_line, expected_tempo, "Chopin tempo lines")
    marked = []
    for no in range(rechts_start, rechts_end + 1):
        marked.append("|" if no in tempo_by_line else lines[no - 1])
    marked_result = measure_voice(chr(10).join(marked))
    _check_expected(marked_result["quarters"], total_expected, "Chopin marked total")
    positions = marked_result["bar_positions"]
    _check_expected(len(positions), len(expected_tempo), "Chopin tempo marker count")

    outside = [(no, int(int(m.group(1))))
               for no in range(1, len(lines) + 1)
               for m in [re.search(BS + BS + "tempo" + BS + "s+2" + BS + "s*=" + BS + "s*(" + BS + "d+)",
                                   _active_text(lines[no - 1]))]
               if m and not (rechts_start <= no <= rechts_end)]
    _check_expected(outside, [(record["midi_tempo_line"], 112)], "Chopin initial MIDI tempo")

    gt = record["grace_tempo_event"]
    tempo10_line = [no for no, half in expected_tempo.items() if half == 10]
    _check_expected(tempo10_line, [gt["tempo_line"]], "Chopin tempo 10 line")
    if not re.search(BS + BS + "tempo" + BS + "s+2=10" + BS + "b", literal_line(lines, gt["tempo_line"])):
        raise ValueError("Missing literal tempo 2=10")
    grace_active = _active_text(line_span(lines, gt["grace_line"], gt["grace_end_line"]))
    if not re.search(BS + BS + "grace" + BS + "s+es" + BS + "b", grace_active):
        raise ValueError("Missing grace es event")
    prefix = line_span(lines, gt["tempo_line"], gt["grace_end_line"])
    if _note_tokens(prefix):
        raise ValueError("Unexpected note between tempo 2=10 and grace es")
    if not (times["line"] < gt["grace_line"] and rechts_start <= times["line"] <= rechts_end):
        raise ValueError("Grace event outside times block")
    durations = _explicit_durations(line_span(lines, rechts_start, gt["grace_end_line"]))
    if not durations:
        raise ValueError("No carried duration before grace")
    _check_expected(durations[-1], gt["grace_carried_duration"], "Chopin grace carried duration")
    base = Fraction(4, int(durations[-1].rstrip(".")))
    ratio = Fraction(int(gt["grace_times_ratio"][0]), int(gt["grace_times_ratio"][1]))
    actual = base * ratio
    _check_expected(actual, _frac(gt["grace_actual_quarters"]), "Chopin grace actual duration")
    midi_len = actual * _frac(gt["midi_grace_factor"])
    _check_expected(midi_len, _frac(gt["grace_performed_offset_quarters"]), "Chopin grace MIDI offset")
    main_beat = positions[list(expected_tempo).index(gt["tempo_line"])]
    _check_expected(main_beat, _frac(gt["main_beat_quarters"]), "Chopin grace main beat")
    performed = main_beat - midi_len
    _check_expected(performed, _frac(gt["performed_position_quarters"]), "Chopin grace performed position")

    events = [{
        "line": record["midi_tempo_line"], "position_quarters": "0",
        "quarter_bpm": 224, "notated_bpm": 112,
    }]
    for (line, half), position in zip(record["tempo_lines"], positions, strict=True):
        pos = performed if int(line) == gt["tempo_line"] else position
        events.append({
            "line": int(line), "position_quarters": str(pos),
            "quarter_bpm": 2 * int(half), "notated_bpm": int(half),
        })
    _check_expected(events, record["expected"]["tempo_events"], "Chopin tempo events")
    _check_expected(len(events), int(record["expected"]["tempo_event_count"]), "Chopin event count")
    return {
        "work_id": record["work_id"], "mutopia_pid": record["mutopia_pid"],
        "verified": True, "proof_kind": record["proof_kind"],
        "total_quarters": str(total_expected),
        "initial_rate_bpm": 224.0,
        "tempo_events": events,
        "voice_quarters": {name: str(value) for name, value in measured.items()},
        "absent_macros": list(record["absent_macros"]),
        "grace_tempo_event": {
            "tempo_line": gt["tempo_line"], "grace_line": gt["grace_line"],
            "grace_note": gt["grace_note"],
            "times_ratio": gt["grace_times_ratio"],
            "carried_duration": gt["grace_carried_duration"],
            "actual_quarters": gt["grace_actual_quarters"],
            "midi_grace_factor": gt["midi_grace_factor"],
            "performed_offset_quarters": gt["grace_performed_offset_quarters"],
            "main_beat_quarters": gt["main_beat_quarters"],
            "performed_position_quarters": gt["performed_position_quarters"],
        },
        "meter_timeline": [{"position_quarters": "0", "meter": list(meter)}],
        "bar_checks_verified": {
            "constant_meter_directives": len(time_hits),
            "pickup_quarters": str(pickup_expected),
            "full_2_2_bars": full_bars,
            "voice_totals_whole_bars": len(measured),
            "partial_directives": len(partial_hits),
        },
    }


def verify_extension_ii_registry(registry_path, sources_dir,
                                 parent_registry_path=None,
                                 extension_i_registry_path=None):
    registry_path = Path(registry_path)
    sources_dir = Path(sources_dir)
    registry = json.loads(registry_path.read_bytes())
    if registry.get("schema") != "gnn-domain-music/meter-change-proof-extension-ii-registry-v1":
        raise ValueError("Unsupported extension II registry schema")
    root = registry_path.parents[2]
    parent_meta = registry["parent_registry"]
    ext1_meta = registry["parent_extension_i_registry"]
    if parent_registry_path is None:
        parent_registry_path = root / parent_meta["path"]
    if extension_i_registry_path is None:
        extension_i_registry_path = root / ext1_meta["path"]
    parent_registry_path = Path(parent_registry_path)
    extension_i_registry_path = Path(extension_i_registry_path)
    verify_sha(parent_registry_path, parent_meta["sha256"])
    verify_sha(extension_i_registry_path, ext1_meta["sha256"])
    parent_receipts = verify_parent_registry(parent_registry_path, parent_registry_path.parent)
    parent_verified = sum(1 for row in parent_receipts if row["verified"])
    parent_blocked = len(parent_receipts) - parent_verified
    _check_expected(parent_verified, int(parent_meta["verified_entry_count"]), "parent verified count")
    _check_expected(parent_blocked, int(parent_meta["still_unsupported_entry_count"]), "parent blocked count")
    ext1 = verify_extension_i(extension_i_registry_path, extension_i_registry_path.parent)
    ext1_verified = ext1["extension"]["verified_entry_count"]
    _check_expected(ext1_verified, int(ext1_meta["verified_entry_count"]), "extension I verified count")

    receipts = []
    work_ids = set()
    for entry in registry["extension_entries"]:
        if entry["proof_status"] != "verified_meter_change_proof_extension_ii":
            raise ValueError(f"Unsupported extension II proof status: {entry['proof_status']}")
        record = entry["proof_record"]
        if record["proof_kind"] != "meter_constant_grace_attached_tempo_ramp":
            raise ValueError(f"Unsupported extension II proof kind: {record['proof_kind']}")
        if entry["work_id"] in work_ids:
            raise ValueError("Duplicate extension II work id")
        work_ids.add(entry["work_id"])
        source = sources_dir / entry["source_file"]
        result = verify_chopin_edition(source, record)
        receipts.append({
            "work_id": entry["work_id"], "mutopia_pid": entry["mutopia_pid"],
            "proof_status": entry["proof_status"], "verified": True, **result,
        })
    ext2_verified = sum(1 for row in receipts if row["verified"])
    screening_verified = parent_verified + ext2_verified
    screening_blocked = 12 - screening_verified
    total_verified = parent_verified + ext1_verified + ext2_verified
    return {
        "schema": "gnn-domain-music/meter-change-proof-extension-ii-verification-v1",
        "parent": {
            "registry": parent_meta["path"], "sha256": parent_meta["sha256"],
            "verified_entry_count": parent_verified,
            "still_unsupported_entry_count": parent_blocked,
            "receipts": parent_receipts,
        },
        "extension_i": {
            "registry": ext1_meta["path"], "sha256": ext1_meta["sha256"],
            "verified_entry_count": ext1_verified,
            "entry_receipts": ext1["extension"]["receipts"],
        },
        "extension_ii": {
            "registry": registry_path.name, "sha256": _sha_file(registry_path),
            "entries_total": len(registry["extension_entries"]),
            "verified_entry_count": ext2_verified,
            "receipts": receipts,
        },
        "screening_entry_count": 12,
        "screening_verified_entry_count": screening_verified,
        "screening_blocked_entry_count": screening_blocked,
        "additional_tracked_verified_entry_count": ext1_verified,
        "additional_tracked_blocked_entry_count": 0,
        "total_verified_entry_count": total_verified,
        "superseded_extension_i_diagnostic_work_ids": list(
            registry.get("supersedes_diagnostic_probes", {}).get("extension_i_work_ids", [])
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--parent-registry", type=Path)
    parser.add_argument("--extension-i-registry", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = verify_extension_ii_registry(
        args.registry, args.sources, args.parent_registry, args.extension_i_registry,
    )
    text = json.dumps(receipt, indent=2) + chr(10)
    if args.receipt:
        args.receipt.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
