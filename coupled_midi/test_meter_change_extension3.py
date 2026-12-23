"""Tests for proof extension III (Chopin Op. 10/5 split-witness clocks)."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.meter_change_extension3 import (
    verify_chopin_op10, verify_extension_iii_registry,
)

REPO = Path(__file__).resolve().parent.parent
EXT = REPO / "real_midi/meter_change_proofs_extension_iii"
REGISTRY = EXT / "registry-extension-iii.json"


class MeterChangeExtension3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_bytes())
        cls.receipt = verify_extension_iii_registry(REGISTRY, EXT)
        cls.entries = {e["work_id"]: e for e in cls.registry["extension_entries"]}
        cls.receipts = {r["work_id"]: r for r in cls.receipt["extension_iii"]["receipts"]}

    def test_counts_and_frozen_parents(self):
        self.assertEqual(self.receipt["parent"]["verified_entry_count"], 4)
        self.assertEqual(self.receipt["parent"]["still_unsupported_entry_count"], 8)
        self.assertEqual(self.receipt["extension_i"]["verified_entry_count"], 1)
        self.assertEqual(self.receipt["extension_ii"]["verified_entry_count"], 4)
        self.assertEqual(self.receipt["extension_iii"]["verified_entry_count"], 2)
        self.assertEqual(self.receipt["screening_verified_entry_count"], 10)
        self.assertEqual(self.receipt["screening_blocked_entry_count"], 2)
        self.assertEqual(self.receipt["total_verified_entry_count"], 11)
        self.assertEqual(set(self.entries), {"chp-10-05-a4", "chp-10-05-let"})

    def test_values_and_split_witnesses(self):
        for work_id, result in self.receipts.items():
            self.assertTrue(result["verified"])
            self.assertEqual(result["proof_status"], "verified_meter_change_proof_extension_iii")
            self.assertEqual(result["total_quarters"], "170")
            self.assertEqual(result["control_voice_total_quarters"], "2631/16")
            self.assertEqual(len(result["tempo_events"]), 41)
            self.assertEqual(result["tempo_events"][0]["bpm"], 116)
            self.assertEqual(result["tempo_events"][0]["position_quarters"], "0")
            self.assertEqual(result["tempo_events"][1]["position_quarters"], "14")
            self.assertEqual(result["tempo_events"][1]["bpm"], 115)
            self.assertEqual(result["tempo_events"][-1]["position_quarters"], "2129/16")
            self.assertEqual(result["tempo_events"][-1]["bpm"], 116)
            self.assertEqual(result["note_voice_quarters"]["global"], "170")
            self.assertEqual(result["note_voice_quarters"]["rechtsHAUPT"], "166")
            self.assertEqual(result["note_voice_quarters"]["linksHAUPT"], "166")
            self.assertEqual(result["note_voice_quarters"]["rechtsSCHLUSS"], "4")
            self.assertEqual(result["note_voice_quarters"]["linksSCHLUSS"], "4")
            self.assertEqual(result["bar_checks_verified"], {
                "constant_meter_directives": 1,
                "partial_directives": 0,
                "full_2_4_bars": 85,
                "combined_note_voice_bars": 4,
                "control_voice_bar_aligned": False,
            })

    def test_rejects_tampering(self):
        entry = self.entries["chp-10-05-a4"]
        original = (EXT / entry["source_file"]).read_text()
        record = entry["proof_record"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / entry["source_file"]
            path.write_text(original)
            bad = deepcopy(record)
            bad["source_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_chopin_op10(path, bad)
            changed = original.replace("\\tempo 4 = 115", "\\tempo 4 = 114", 1)
            path.write_text(changed)
            bad = deepcopy(record)
            bad["source_sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_chopin_op10(path, bad)
            path.write_text(original)
            bad = deepcopy(record)
            bad["expected"] = dict(bad["expected"], full_bars=84)
            with self.assertRaises(ValueError):
                verify_chopin_op10(path, bad)
            bad = deepcopy(record)
            bad["expected"] = dict(bad["expected"]); bad["expected"]["voice_quarters"] = dict(bad["expected"]["voice_quarters"], **{"global": "168"})
            with self.assertRaises(ValueError):
                verify_chopin_op10(path, bad)

    def test_deterministic(self):
        entry = self.entries["chp-10-05-let"]
        source = EXT / entry["source_file"]
        self.assertEqual(verify_chopin_op10(source, entry["proof_record"]),
                         verify_chopin_op10(source, entry["proof_record"]))
        self.assertEqual(self.receipt, verify_extension_iii_registry(REGISTRY, EXT))


if __name__ == "__main__":
    unittest.main()
