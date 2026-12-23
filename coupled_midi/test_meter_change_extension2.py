"""Tests for proof extension II (Chopin Op. 25/2 grace-aware clocks)."""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.meter_change_extension2 import (
    verify_chopin_edition, verify_extension_ii_registry,
)

REPO = Path(__file__).resolve().parent.parent
EXT = REPO / "real_midi/meter_change_proofs_extension_ii"
REGISTRY = EXT / "registry-extension-ii.json"


class MeterChangeExtension2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_bytes())
        cls.receipt = verify_extension_ii_registry(REGISTRY, EXT)
        cls.by_id = {e["work_id"]: e for e in cls.registry["extension_entries"]}
        cls.receipts = {r["work_id"]: r for r in cls.receipt["extension_ii"]["receipts"]}

    def test_parent_and_extension_i_frozen(self):
        self.assertEqual(self.receipt["parent"]["verified_entry_count"], 4)
        self.assertEqual(self.receipt["parent"]["still_unsupported_entry_count"], 8)
        self.assertEqual(self.receipt["extension_i"]["verified_entry_count"], 1)
        parent_ids = {e["work_id"] for e in self.registry["extension_entries"]}
        self.assertEqual(parent_ids, {
            "a4-PS-chopin-25-02-i", "a4-chopin-25-02-wfp",
            "letter-PS-chopin-25-02-i", "letter-chopin-25-02-wfp",
        })
        self.assertEqual(self.receipt["extension_ii"]["entries_total"], 4)
        self.assertEqual(self.receipt["extension_ii"]["verified_entry_count"], 4)

    def test_combined_counts_and_remaining_blocked(self):
        self.assertEqual(self.receipt["screening_entry_count"], 12)
        self.assertEqual(self.receipt["screening_verified_entry_count"], 8)
        self.assertEqual(self.receipt["screening_blocked_entry_count"], 4)
        self.assertEqual(self.receipt["additional_tracked_verified_entry_count"], 1)
        self.assertEqual(self.receipt["total_verified_entry_count"], 9)
        verified_ii = set(self.receipts)
        remaining = {
            row["work_id"] for row in self.receipt["parent"]["receipts"]
            if not row["verified"] and row["work_id"] not in verified_ii
        }
        self.assertEqual(remaining, {
            "SchubertF-D965-DerHirtAufDemFelsen", "morceau-de-concert",
            "chp-10-05-a4", "chp-10-05-let",
        })

    def test_chopin_edition_values_and_grace_clock(self):
        for work_id, result in self.receipts.items():
            self.assertTrue(result["verified"])
            self.assertEqual(result["proof_status"], "verified_meter_change_proof_extension_ii")
            self.assertEqual(result["total_quarters"], "277")
            self.assertEqual(len(result["tempo_events"]), 16)
            self.assertEqual(set(result["voice_quarters"].values()), {"277"})
            self.assertEqual(result["tempo_events"][0], {
                "line": self.by_id[work_id]["proof_record"]["midi_tempo_line"],
                "position_quarters": "0", "quarter_bpm": 224, "notated_bpm": 112,
            })
            self.assertEqual(result["tempo_events"][1]["position_quarters"], "261")
            self.assertEqual(result["tempo_events"][1]["quarter_bpm"], 220)
            # index 14 is 2=10 (after initial event + 12 ramp marks 110..65 + 2=35)
            grace_event = result["tempo_events"][14]
            self.assertEqual(grace_event["quarter_bpm"], 20)
            self.assertEqual(grace_event["position_quarters"], "3223/12")
            self.assertEqual(result["tempo_events"][13]["position_quarters"], "805/3")
            self.assertEqual(result["tempo_events"][15]["position_quarters"], "269")
            self.assertEqual(result["tempo_events"][15]["quarter_bpm"], 100)
            gt = result["grace_tempo_event"]
            self.assertEqual(gt["actual_quarters"], "1/3")
            self.assertEqual(gt["midi_grace_factor"], "1/4")
            self.assertEqual(gt["performed_offset_quarters"], "1/12")
            self.assertEqual(gt["main_beat_quarters"], "806/3")
            self.assertEqual(gt["performed_position_quarters"], "3223/12")
            self.assertEqual(result["bar_checks_verified"], {
                "constant_meter_directives": 1,
                "pickup_quarters": "1",
                "full_2_2_bars": 69,
                "voice_totals_whole_bars": len(result["voice_quarters"]),
                "partial_directives": 1,
            })
        self.assertEqual(self.receipts["letter-chopin-25-02-wfp"]["absent_macros"], ["pedal"])
        self.assertEqual(self.receipts["a4-chopin-25-02-wfp"]["absent_macros"], [])

    def test_rejects_tampered_source_and_grace_model(self):
        entry = self.by_id["a4-chopin-25-02-wfp"]
        original = (EXT / entry["source_file"]).read_text()
        record = entry["proof_record"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "a4-chopin-25-02-wfp.ly"
            path.write_text(original)
            bad = deepcopy(record)
            bad["source_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_chopin_edition(path, bad)
            changed = original.replace("\\tempo 2=35", "\\tempo 2=36", 1)
            path.write_text(changed)
            bad = deepcopy(record)
            bad["source_sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_chopin_edition(path, bad)
            changed = original.replace("\\grace", "_grace_disabled_", 1)
            path.write_text(changed)
            bad = deepcopy(record)
            bad["source_sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_chopin_edition(path, bad)
            path.write_text(original)
            bad = deepcopy(record)
            bad["grace_tempo_event"] = dict(bad["grace_tempo_event"], performed_position_quarters="806/3")
            with self.assertRaises(ValueError):
                verify_chopin_edition(path, bad)
            bad = deepcopy(record)
            bad["grace_tempo_event"] = dict(bad["grace_tempo_event"], grace_carried_duration="4")
            with self.assertRaises(ValueError):
                verify_chopin_edition(path, bad)

    def test_deterministic(self):
        entry = self.by_id["a4-PS-chopin-25-02-i"]
        source = EXT / entry["source_file"]
        one = verify_chopin_edition(source, entry["proof_record"])
        two = verify_chopin_edition(source, entry["proof_record"])
        self.assertEqual(one, two)
        self.assertEqual(self.receipt, verify_extension_ii_registry(REGISTRY, EXT))


if __name__ == "__main__":
    unittest.main()
