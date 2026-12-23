"""Pinned protocol, preflight and receipt helper for proof extension I."""

import argparse
import json
from pathlib import Path

from coupled_midi.meter_change_extension import (
    probe_registry, verify_extension_registry,
)
from coupled_midi.meter_change_source import verify_sha
from coupled_midi.meter_change_proofs import verify_registry as verify_parent_registry
from coupled_midi.tempo_gate import HERE
from real_midi.study import save_json, sha

ROOT = HERE.parent
DEFAULT_FREEZE = HERE / "meter-change-extension-protocol.json"
EXT_DIR = ROOT / "real_midi/meter_change_proofs_extension"
PARENT_REGISTRY = ROOT / "real_midi/meter_change_proofs/registry.json"


def _freeze_paths():
    return [
        PARENT_REGISTRY,
        HERE / "meter_change_proofs.py",
        HERE / "meter_change_source.py",
        HERE / "meter_change_extension.py",
        HERE / "meter_change_source_ext.py",
        HERE / "meter_change_extension_benchmark.py",
        HERE / "test_meter_change_extension.py",
        EXT_DIR / "registry-extension.json",
        EXT_DIR / "SchubertF-D828_DieJungeNonne.ly",
        EXT_DIR / "SchubertF-D828_DieJungeNonne.mid",
        EXT_DIR / "a4-PS-chopin-25-02-i.ly",
        EXT_DIR / "a4-chopin-25-02-wfp.ly",
        EXT_DIR / "letter-PS-chopin-25-02-i.ly",
        EXT_DIR / "letter-chopin-25-02-wfp.ly",
        EXT_DIR / "chopin-op25-02-publisher.mid",
    ]


def write_freeze(path):
    payload = {
        "schema": "gnn-domain-music/meter-change-proof-extension-protocol-v1",
        "parent_registry": {
            "path": "real_midi/meter_change_proofs/registry.json",
            "sha256": sha(PARENT_REGISTRY),
        },
        "parent_protocol": {
            "path": "coupled_midi/long-dwell-protocol.json",
            "sha256": sha(HERE / "long-dwell-protocol.json"),
        },
        "sha256": {
            p.relative_to(ROOT).as_posix(): sha(p) for p in _freeze_paths()
        },
    }
    save_json(path, payload)
    return payload


def check_freeze(path):
    data = json.loads(Path(path).read_bytes())
    if sha(PARENT_REGISTRY) != data["parent_registry"]["sha256"]:
        raise ValueError("Parent meter-change proof registry changed")
    if sha(HERE / "long-dwell-protocol.json") != data["parent_protocol"]["sha256"]:
        raise ValueError("Parent long-dwell protocol changed")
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
    registry_path = EXT_DIR / "registry-extension.json"
    receipt = verify_extension_registry(registry_path, EXT_DIR)
    probes = probe_registry(registry_path, EXT_DIR)
    if not args.preflight:
        save_json(args.output / "proof-verification.json", receipt)
        print(json.dumps({
            "parent_verified": receipt["parent"]["verified_entry_count"],
            "extension_verified": receipt["extension"]["verified_entry_count"],
            "total_verified": receipt["total_verified_entry_count"],
        }, indent=2))
        return
    parent = verify_parent_registry(PARENT_REGISTRY, PARENT_REGISTRY.parent)
    payload = {
        "freeze": freeze,
        "parent_receipts": len(parent),
        "parent_verified": sum(1 for row in parent if row["verified"]),
        "extension_verified": receipt["extension"]["verified_entry_count"],
        "total_verified": receipt["total_verified_entry_count"],
        "screening_blocked": receipt["screening_blocked_entry_count"],
        "chopin_probes": [
            {"work_id": p["work_id"], "voice_quarters": p["voice_quarters"],
             "absent_macros": p["absent_macros"],
             "source_tempo_events": len(p["source_tempo_events"])}
            for p in probes
        ],
        "d828_receipt": receipt["extension"]["receipts"][0],
    }
    save_json(args.output / "preflight.json", payload)
    print(json.dumps({
        "parent_verified": payload["parent_verified"],
        "extension_verified": payload["extension_verified"],
        "total_verified": payload["total_verified"],
        "chopin_probes": len(payload["chopin_probes"]),
        "freeze_sha256": freeze["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
