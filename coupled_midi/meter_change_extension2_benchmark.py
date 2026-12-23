"""Pinned protocol, preflight and receipt helper for proof extension II."""

import argparse
import json
from pathlib import Path

from coupled_midi.meter_change_extension2 import verify_extension_ii_registry
from coupled_midi.tempo_gate import HERE
from real_midi.study import save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "meter-change-extension-ii-protocol.json"
EXT2 = ROOT / "real_midi/meter_change_proofs_extension_ii"
EXT1 = ROOT / "real_midi/meter_change_proofs_extension"
PARENT = ROOT / "real_midi/meter_change_proofs"


def _freeze_paths():
    return [
        PARENT / "registry.json",
        HERE / "meter_change_proofs.py",
        HERE / "meter_change_source.py",
        EXT1 / "registry-extension.json",
        HERE / "meter_change_extension.py",
        HERE / "meter_change_source_ext.py",
        HERE / "meter-change-extension-protocol.json",
        HERE / "meter_change_extension2.py",
        HERE / "meter_change_extension2_benchmark.py",
        HERE / "test_meter_change_extension2.py",
        EXT2 / "registry-extension-ii.json",
        EXT2 / "a4-PS-chopin-25-02-i.ly",
        EXT2 / "a4-chopin-25-02-wfp.ly",
        EXT2 / "letter-PS-chopin-25-02-i.ly",
        EXT2 / "letter-chopin-25-02-wfp.ly",
        EXT2 / "chopin-op25-02-publisher.mid",
    ]


def write_freeze(path):
    payload = {
        "schema": "gnn-domain-music/meter-change-proof-extension-ii-protocol-v1",
        "parent_registry": {
            "path": "real_midi/meter_change_proofs/registry.json",
            "sha256": sha(PARENT / "registry.json"),
        },
        "parent_extension_i_registry": {
            "path": "real_midi/meter_change_proofs_extension/registry-extension.json",
            "sha256": sha(EXT1 / "registry-extension.json"),
        },
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in _freeze_paths()},
    }
    save_json(path, payload)
    return payload


def check_freeze(path):
    data = json.loads(Path(path).read_bytes())
    if sha(PARENT / "registry.json") != data["parent_registry"]["sha256"]:
        raise ValueError("Parent meter-change proof registry changed")
    if sha(EXT1 / "registry-extension.json") != data["parent_extension_i_registry"]["sha256"]:
        raise ValueError("Extension I registry changed")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--write-freeze", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.write_freeze:
        payload = write_freeze(args.freeze)
        print(f"Wrote freeze {args.freeze} ({len(payload['sha256'])} inputs, sha256={sha(args.freeze)})")
        return
    freeze = check_freeze(args.freeze)
    registry_path = EXT2 / "registry-extension-ii.json"
    receipt = verify_extension_ii_registry(registry_path, EXT2)
    if not args.preflight:
        save_json(args.output / "proof-verification.json", receipt)
        print(json.dumps({
            "screening_verified": receipt["screening_verified_entry_count"],
            "screening_blocked": receipt["screening_blocked_entry_count"],
            "extension_ii_verified": receipt["extension_ii"]["verified_entry_count"],
            "total_verified": receipt["total_verified_entry_count"],
        }, indent=2))
        return
    payload = {
        "freeze": freeze,
        "parent_verified": receipt["parent"]["verified_entry_count"],
        "parent_blocked": receipt["parent"]["still_unsupported_entry_count"],
        "extension_i_verified": receipt["extension_i"]["verified_entry_count"],
        "extension_ii_verified": receipt["extension_ii"]["verified_entry_count"],
        "screening_verified": receipt["screening_verified_entry_count"],
        "screening_blocked": receipt["screening_blocked_entry_count"],
        "total_verified": receipt["total_verified_entry_count"],
        "extension_ii_works": [
            {"work_id": r["work_id"], "total_quarters": r["total_quarters"],
             "tempo_events": len(r["tempo_events"]),
             "grace_performed_position": r["grace_tempo_event"]["performed_position_quarters"],
             "voice_quarters": r["voice_quarters"],
             "absent_macros": r["absent_macros"]}
            for r in receipt["extension_ii"]["receipts"]
        ],
    }
    save_json(args.output / "preflight.json", payload)
    print(json.dumps({
        "parent_verified": payload["parent_verified"],
        "extension_i_verified": payload["extension_i_verified"],
        "extension_ii_verified": payload["extension_ii_verified"],
        "screening_verified": payload["screening_verified"],
        "screening_blocked": payload["screening_blocked"],
        "total_verified": payload["total_verified"],
        "freeze_sha256": freeze["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
