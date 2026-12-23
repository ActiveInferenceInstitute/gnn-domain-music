"""Verified cue loader for the long-dwell compressed study."""

from fractions import Fraction
import json
from pathlib import Path

from coupled_midi.beyond_eight_bar_source import BeyondEightBarCue
from coupled_midi.meter_change_proofs import verify_entry
from coupled_midi.tempo_gate import HERE
from real_midi.study import sha

REGISTRY = HERE.parent / "real_midi/meter_change_proofs/registry.json"


def read_long_dwell_cue(path, expected_sha, record):
    path = Path(path)
    if sha(path) != expected_sha:
        raise ValueError("Publisher LilyPond source digest changed")
    registry = json.loads(REGISTRY.read_bytes())
    entry = next((item for item in registry["entries"] if item.get("work_id") == record["proof_work_id"]), None)
    if entry is None or entry["proof_status"] != "verified_meter_change_proof":
        raise ValueError(f"No verified meter-change proof for {record.get('proof_work_id')}")
    receipt = verify_entry(path, entry)
    if not receipt["verified"]:
        raise ValueError("Meter-change proof did not verify")
    rates = tuple(Fraction(str(x)) for x in record["rates_bpm"])
    dwells = tuple(Fraction(str(x)) for x in record["dwell_quarters"])
    elapsed = Fraction(str(record["elapsed_quarters"]))
    if tuple(Fraction(str(x)) for x in receipt["rates_bpm"]) != rates:
        raise ValueError("Registered rates disagree with meter-change proof")
    if tuple(Fraction(str(x)) for x in receipt["dwell_quarters"]) != dwells:
        raise ValueError("Registered dwells disagree with meter-change proof")
    if Fraction(receipt["elapsed_quarters"]) != elapsed:
        raise ValueError("Registered elapsed position disagrees with meter-change proof")
    meter = tuple(int(x) for x in record["bar_meter"])
    if min(meter) <= 0:
        raise ValueError("Meter must be positive")
    bar_length = Fraction(4 * meter[0], meter[1])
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
            raise ValueError(f"Registered {key}={record[key]} disagrees with proof {value}")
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
        pickup_quarters=Fraction(str(record.get("pickup_quarters", 0))),
    )
