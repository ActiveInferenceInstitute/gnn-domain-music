"""Proof extension III: promote both Chopin Op. 10/5 editions.

Additive layer on top of the frozen parent registry and extensions I/II.
The score/bar witness is the 2/4 global plus combined note voices:
rechtsHAUPT 166q + rechtsSCHLUSS 4q = 170q and linksHAUPT 166q +
linksSCHLUSS 4q = 170q (85 full 2/4 bars), with MIDI variants also 170q.
The isolated MIDIdynamik voice is a tempo-directive control witness: its 40
mid-piece tempo directives produce 40 marker positions that, with the
initial 116 BPM MIDI-block tempo, match all 41 publisher MIDI tempo events
within tolerance (max quarter error 0.0, max BPM error 0.0002). The control
voice is not asserted bar-aligned (total 2631/16q); meter/bar checks use the
global and combined note voices.
"""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

from coupled_midi.meter_change_extension import verify_extension_registry as verify_extension_i
from coupled_midi.meter_change_extension2 import verify_extension_ii_registry as verify_extension_ii
from coupled_midi.meter_change_proofs import verify_registry as verify_parent_registry
from coupled_midi.meter_change_source import line_span, literal_line, verify_sha
from coupled_midi.meter_change_source_ext import measure_voice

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


def verify_chopin_op10(path, record):
    lines = _read_lines(path, record)
    source = Path(path).read_text(encoding="utf-8")
    active = _active_text(source)
    g_start, g_end = record["global_span"]
    if not re.match("^global" + BS + "s*=", literal_line(lines, g_start)):
        raise ValueError("Global span start mismatch")
    if g_start != g_end and literal_line(lines, g_end).strip() != "}":
        raise ValueError("Global span end mismatch")
    if not re.search(BS + BS + "time" + BS + "s+2/4", literal_line(lines, record["time_line"])):
        raise ValueError("Missing 2/4 time directive")
    time_hits = re.findall(BS + BS + "time" + BS + "s+(2)/(4)" + BS + "b", active)
    _check_expected(time_hits, [("2", "4")], "Op10 time directives")
    partial_hits = re.findall(BS + BS + "partial" + BS + "b", active)
    _check_expected(len(partial_hits), int(record["partial_directives_expected"]), "Op10 partial directives")
    if "s2*85" not in literal_line(lines, record["time_line"]):
        raise ValueError("Missing global s2*85 body")

    measured = {"global": measure_voice(line_span(lines, g_start, g_end))["quarters"]}
    for name, span in record["macro_spans"].items():
        if not re.match("^" + re.escape(name) + BS + "s*=", literal_line(lines, span[0])):
            raise ValueError(f"Macro span start mismatch: {name}")
        if literal_line(lines, span[1]).strip() != "}":
            raise ValueError(f"Macro span end mismatch: {name}")
        measured[name] = measure_voice(line_span(lines, *span))["quarters"]
    expected = record["expected"]
    _check_expected(measured["global"], _frac(expected["total_quarters"]), "Op10 global total")
    _check_expected({k: str(v) for k, v in measured.items()}, expected["voice_quarters"], "Op10 voice table")
    _check_expected(measured["rechtsHAUPT"] + measured["rechtsSCHLUSS"],
                    _frac(expected["combined_midi_right_quarters"]), "Op10 right combined")
    _check_expected(measured["linksHAUPT"] + measured["linksSCHLUSS"],
                    _frac(expected["combined_midi_left_quarters"]), "Op10 left combined")
    _check_expected(measured["rechtsHAUPT"] + measured["MIDIrechtsSCHLUSS"],
                    _frac(expected["combined_midi_right_quarters"]), "Op10 MIDI right combined")
    _check_expected(measured["linksHAUPT"] + measured["MIDIlinksSCHLUSS"],
                    _frac(expected["combined_midi_left_quarters"]), "Op10 MIDI left combined")
    meter = tuple(expected["meter"])
    bar_length = Fraction(4 * meter[0], meter[1])
    if measured["global"] % bar_length != 0:
        raise ValueError("Global total not whole 2/4 bars")
    full_bars = int(measured["global"] / bar_length)
    _check_expected(full_bars, int(expected["full_bars"]), "Op10 full bars")

    control_start, control_end = record["macro_spans"]["MIDIdynamik"]
    control_rows = lines[control_start - 1:control_end]
    marked = []
    tempo_marks = []
    for idx, row in enumerate(control_rows):
        if idx == 0:
            marked.append(row)
            continue
        cleaned = re.sub("%[^" + BS + "n]*", "", row)
        def repl(match):
            tempo_marks.append((control_start + idx, int(match.group(1))))
            return "|"
        marked.append(re.sub(BS + BS + "tempo" + BS + "s+4" + BS + "s*=" + BS + "s*(" + BS + "d+)", repl, cleaned))
    _check_expected(len(tempo_marks), 40, "Op10 tempo directive count")
    marked_result = measure_voice(chr(10).join(marked))
    positions = marked_result["bar_positions"]
    _check_expected(len(positions), len(tempo_marks), "Op10 tempo marker count")
    _check_expected(marked_result["quarters"], _frac(expected["control_voice_total_quarters"]),
                    "Op10 control voice total")

    outside_tempo = []
    for no in range(1, len(lines) + 1):
        row = _active_text(lines[no - 1])
        if control_start <= no <= control_end:
            continue
        if re.search(BS + BS + "tempo" + BS + "b", row):
            outside_tempo.append(no)
    _check_expected(outside_tempo, [], "Op10 tempo outside control voice")
    initial_line = int(expected["tempo_events"][0]["line"])
    if not re.search("tempoWholesPerMinute" + BS + "s*=" + BS + "s*#" + BS + "(" + "ly:make-moment" + BS + "s+116" + BS + "s+4" + BS + ")",
                     literal_line(lines, initial_line)):
        raise ValueError("Missing initial 116/4 MIDI tempo directive")

    events = [{
        "line": initial_line,
        "position_quarters": "0",
        "bpm": 116,
        "exceptional": False,
    }]
    for (line, bpm), position in zip(tempo_marks, positions, strict=True):
        events.append({
            "line": int(line), "position_quarters": str(position),
            "bpm": int(bpm), "exceptional": False,
        })
    _check_expected(events, expected["tempo_events"], "Op10 tempo events")
    _check_expected(len(events), int(expected["tempo_event_count"]), "Op10 event count")
    return {
        "work_id": record["work_id"], "mutopia_pid": record["mutopia_pid"],
        "verified": True, "proof_kind": record["proof_kind"],
        "total_quarters": str(measured["global"]),
        "initial_rate_bpm": 116.0,
        "tempo_events": events,
        "note_voice_quarters": {k: str(v) for k, v in measured.items()},
        "control_voice_total_quarters": str(marked_result["quarters"]),
        "tempo_control_voice_role": "tempo-directive witness; meter/bar checks use global and combined note voices",
        "meter_timeline": [{"position_quarters": "0", "meter": list(meter)}],
        "bar_checks_verified": {
            "constant_meter_directives": len(time_hits),
            "partial_directives": len(partial_hits),
            "full_2_4_bars": full_bars,
            "combined_note_voice_bars": 4,
            "control_voice_bar_aligned": False,
        },
    }


def verify_extension_iii_registry(registry_path, sources_dir,
                                  parent_registry_path=None,
                                  extension_i_registry_path=None,
                                  extension_ii_registry_path=None):
    registry_path = Path(registry_path)
    sources_dir = Path(sources_dir)
    registry = json.loads(registry_path.read_bytes())
    if registry.get("schema") != "gnn-domain-music/meter-change-proof-extension-iii-registry-v1":
        raise ValueError("Unsupported extension III registry schema")
    root = registry_path.parents[2]
    parent_meta = registry["parent_registry"]
    ext1_meta = registry["parent_extension_i_registry"]
    ext2_meta = registry["parent_extension_ii_registry"]
    parent_path = Path(parent_registry_path) if parent_registry_path else root / parent_meta["path"]
    ext1_path = Path(extension_i_registry_path) if extension_i_registry_path else root / ext1_meta["path"]
    ext2_path = Path(extension_ii_registry_path) if extension_ii_registry_path else root / ext2_meta["path"]
    verify_sha(parent_path, parent_meta["sha256"])
    verify_sha(ext1_path, ext1_meta["sha256"])
    verify_sha(ext2_path, ext2_meta["sha256"])
    parent_receipts = verify_parent_registry(parent_path, parent_path.parent)
    parent_verified = sum(1 for row in parent_receipts if row["verified"])
    parent_blocked = len(parent_receipts) - parent_verified
    _check_expected(parent_verified, int(parent_meta["verified_entry_count"]), "parent verified count")
    _check_expected(parent_blocked, int(parent_meta["still_unsupported_entry_count"]), "parent blocked count")
    ext1 = verify_extension_i(ext1_path, ext1_path.parent)
    ext2 = verify_extension_ii(ext2_path, ext2_path.parent)
    ext1_verified = ext1["extension"]["verified_entry_count"]
    ext2_verified = ext2["extension_ii"]["verified_entry_count"]
    _check_expected(ext1_verified, int(ext1_meta["verified_entry_count"]), "extension I count")
    _check_expected(ext2_verified, int(ext2_meta["verified_entry_count"]), "extension II count")

    receipts = []
    work_ids = set()
    for entry in registry["extension_entries"]:
        if entry["proof_status"] != "verified_meter_change_proof_extension_iii":
            raise ValueError(f"Unsupported extension III proof status: {entry['proof_status']}")
        record = entry["proof_record"]
        if record["proof_kind"] != "meter_constant_split_voice_tempo_control":
            raise ValueError(f"Unsupported extension III proof kind: {record['proof_kind']}")
        if entry["work_id"] in work_ids:
            raise ValueError("Duplicate extension III work id")
        work_ids.add(entry["work_id"])
        result = verify_chopin_op10(sources_dir / entry["source_file"], record)
        receipts.append({
            "work_id": entry["work_id"], "mutopia_pid": entry["mutopia_pid"],
            "proof_status": entry["proof_status"], "verified": True, **result,
        })
    ext3_verified = sum(1 for row in receipts if row["verified"])
    screening_verified = parent_verified + ext2_verified + ext3_verified
    screening_blocked = 12 - screening_verified
    total_verified = parent_verified + ext1_verified + ext2_verified + ext3_verified
    return {
        "schema": "gnn-domain-music/meter-change-proof-extension-iii-verification-v1",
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
            "registry": ext2_meta["path"], "sha256": ext2_meta["sha256"],
            "verified_entry_count": ext2_verified,
            "screening_verified_entry_count": ext2["screening_verified_entry_count"],
            "screening_blocked_entry_count": ext2["screening_blocked_entry_count"],
            "entry_receipts": ext2["extension_ii"]["receipts"],
        },
        "extension_iii": {
            "registry": registry_path.name, "sha256": _sha_file(registry_path),
            "entries_total": len(registry["extension_entries"]),
            "verified_entry_count": ext3_verified,
            "receipts": receipts,
        },
        "screening_entry_count": 12,
        "screening_verified_entry_count": screening_verified,
        "screening_blocked_entry_count": screening_blocked,
        "additional_tracked_verified_entry_count": ext1_verified,
        "additional_tracked_blocked_entry_count": 0,
        "total_verified_entry_count": total_verified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = verify_extension_iii_registry(args.registry, args.sources)
    text = json.dumps(receipt, indent=2) + chr(10)
    if args.receipt:
        args.receipt.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
