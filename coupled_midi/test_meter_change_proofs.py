"""Tests for meter-change-aware LilyPond proofs and registry coverage."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.meter_change_proofs import (
    verify_carcassi, verify_d210, verify_grieg, verify_naujalis, verify_registry,
)
from coupled_midi.meter_change_source import measure_voice

REPO = Path(__file__).resolve().parent.parent
PROOFS = REPO / "real_midi/meter_change_proofs"
REGISTRY = PROOFS / "registry.json"


class MeterChangeProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_bytes())
        cls.by_id = {e["work_id"]: e for e in cls.registry["entries"]}
        cls.receipts = {r["work_id"]: r for r in verify_registry(REGISTRY, PROOFS)}

    def test_registry_covers_all_twelve_screening_entries(self):
        entries = self.registry["entries"]
        self.assertEqual(len(entries), 12)
        verified = [e for e in entries if e["proof_status"] == "verified_meter_change_proof"]
        unresolved = [e for e in entries if e["proof_status"] != "verified_meter_change_proof"]
        self.assertEqual(len(verified), 4)
        self.assertEqual(len(unresolved), 8)
        self.assertTrue(all(e.get("blocker") for e in unresolved))
        pids = sorted({e["mutopia_pid"] for e in entries})
        self.assertEqual(pids, ["1554", "1579", "2209", "27", "757", "781", "926", "970"])
        for entry in verified:
            receipt = self.receipts[entry["work_id"]]
            self.assertTrue(receipt["verified"])
            self.assertTrue(receipt["proof_kind"])
        for entry in unresolved:
            receipt = self.receipts[entry["work_id"]]
            self.assertFalse(receipt["verified"])
            self.assertTrue(receipt["blocker"])

    def test_grieg_meter_change_values(self):
        r = self.receipts["grieg-op65-6"]
        self.assertEqual(r["elapsed_quarters"], "224")
        self.assertEqual(r["dwell_quarters"], ["164"])
        self.assertEqual(r["rates_bpm"], [120.0, 90.0, 120.0])
        self.assertEqual(r["cut_quarters"], ["224", "388"])
        self.assertEqual([item["meter"] for item in r["meter_timeline"]], [[4, 4], [2, 4], [4, 4]])
        self.assertGreater(r["bar_checks_verified"]["dwell_2_4_bars"], 60)

    def test_naujalis_meter_change_values(self):
        r = self.receipts["naujalis-op7-popule"]
        self.assertEqual(r["elapsed_quarters"], "152")
        self.assertEqual(r["dwell_quarters"], ["140"])
        self.assertEqual(r["rates_bpm"], [70.0, 100.0, 70.0])
        self.assertEqual(r["total_quarters"], "336")
        self.assertEqual(
            [(item["position_quarters"], item["meter"]) for item in r["meter_timeline"]],
            [("0", [4, 4]), ("78", [3, 4]), ("87", [4, 4]), ("95", [3, 4]), ("104", [4, 4])],
        )

    def test_schubert_d210_macro_values(self):
        r = self.receipts["schubert-d210"]
        self.assertEqual(r["elapsed_quarters"], "2")
        self.assertEqual(r["dwell_quarters"], ["40"])
        self.assertEqual(r["rates_bpm"], [60.0, 30.0, 15.0])
        self.assertEqual(r["total_quarters"], "44")

    def test_carcassi_sixteen_preludes_and_tempo_positions(self):
        r = self.receipts["carcassi-method-preludes"]
        self.assertEqual(len(r["preludes"]), 16)
        self.assertEqual(r["total_quarters"], "636")
        self.assertEqual(len(r["tempo_events"]), 16)
        distinct = [(e["position_quarters"], e["bpm"]) for i, e in enumerate(r["tempo_events"])
                    if i == 0 or e["bpm"] != r["tempo_events"][i - 1]["bpm"]]
        self.assertEqual(distinct, [
            ("0", 90), ("36", 60), ("167", 72), ("218", 60), ("317", 120),
            ("383", 60), ("462", 120), ("516", 90), ("570", 60),
        ])
        self.assertEqual(r["preludes"]["Six"]["duration_quarters"], "48")
        self.assertEqual(r["preludes"]["Six"]["meter"], [3, 4])
        self.assertEqual(r["preludes"]["Ten"]["duration_quarters"], "60")

    def test_proof_rejects_tampered_source_and_record(self):
        entry = self.by_id["grieg-op65-6"]
        record = deepcopy(entry["proof_record"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "troldhaugen.ly"
            original = (PROOFS / entry["source_file"]).read_text()
            path.write_text(original)
            # SHA check
            bad = deepcopy(record)
            bad["source_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_grieg(path, bad)
            # Tampered tempo line with updated SHA
            tampered = original.replace("\\tempo 4=90", "\\tempo 4=91", 1)
            path.write_text(tampered)
            bad = deepcopy(record)
            bad["source_sha256"] = hashlib.sha256(tampered.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_grieg(path, bad)
            # Tampered expected value with original source
            path.write_text(original)
            bad = deepcopy(record)
            bad["expected"] = dict(bad["expected"], elapsed_quarters="225")
            with self.assertRaises(ValueError):
                verify_grieg(path, bad)

    def test_proof_entry_points_are_deterministic(self):
        for work_id, entry in self.by_id.items():
            if entry["proof_status"] != "verified_meter_change_proof":
                continue
            record = entry["proof_record"]
            source = PROOFS / entry["source_file"]
            fn = {
                "meter_change_linear_repeat_unfold": verify_grieg,
                "meter_change_partial_make_moment": verify_naujalis,
                "meter_constant_macro_silence": verify_d210,
                "meter_change_macro_concat_16_preludes": verify_carcassi,
            }[record["proof_kind"]]
            first = fn(source, record)
            second = fn(source, record)
            self.assertEqual(first, second)

    def test_voice_duration_primitives(self):
        a = measure_voice("\\times 2/3 { c8 d e }", strip_outer_declaration=False)
        b = measure_voice("\\tuplet 3/2 4 { c8 d e }", strip_outer_declaration=False)
        self.assertEqual(a["quarters"], b["quarters"])
        self.assertEqual(a["quarters"], 1)
        repeated = measure_voice("\\repeat volta 2 { c4 d4 e4 f4 }", strip_outer_declaration=False)
        self.assertEqual(repeated["quarters"], 8)
        simultaneous = measure_voice("<< { c4 d4 } \\\\ { e2 } >>", strip_outer_declaration=False)
        self.assertEqual(simultaneous["quarters"], 2)


if __name__ == "__main__":
    unittest.main()
