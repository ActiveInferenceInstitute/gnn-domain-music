"""Tests for proof extension I, extended grammar, and preserved Chopin blockers."""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.meter_change_extension import (
    probe_registry, verify_d828, verify_extension_registry,
)
from coupled_midi.meter_change_source_ext import measure_voice

REPO = Path(__file__).resolve().parent.parent
EXT = REPO / "real_midi/meter_change_proofs_extension"
REGISTRY = EXT / "registry-extension.json"


class MeterChangeExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_bytes())
        cls.receipt = verify_extension_registry(REGISTRY, EXT)
        cls.entry = cls.registry["extension_entries"][0]
        cls.record = cls.entry["proof_record"]
        cls.d828 = cls.receipt["extension"]["receipts"][0]
        cls.probes = probe_registry(REGISTRY, EXT)

    def test_parent_registry_frozen_and_still_four_of_twelve(self):
        parent = self.registry["parent_registry"]
        self.assertEqual(parent["sha256"], self.receipt["parent"]["sha256"])
        self.assertEqual(self.receipt["parent"]["verified_entry_count"], 4)
        self.assertEqual(self.receipt["parent"]["still_unsupported_entry_count"], 8)
        self.assertEqual(self.receipt["screening_entry_count"], 12)
        self.assertEqual(self.receipt["screening_verified_entry_count"], 4)
        self.assertEqual(self.receipt["screening_blocked_entry_count"], 8)

    def test_extension_promotes_only_tracked_d828(self):
        self.assertEqual(self.receipt["extension"]["entries_total"], 1)
        self.assertEqual(self.receipt["extension"]["verified_entry_count"], 1)
        self.assertEqual(self.receipt["additional_tracked_verified_entry_count"], 1)
        self.assertEqual(self.receipt["additional_tracked_blocked_entry_count"], 0)
        self.assertEqual(self.receipt["total_verified_entry_count"], 5)
        self.assertEqual(self.d828["work_id"], "schubert-d828")
        self.assertEqual(self.d828["mutopia_pid"], "1549")
        self.assertTrue(self.d828["verified"])
        self.assertEqual(self.d828["proof_status"], "verified_meter_change_proof_extension")

    def test_d828_exact_clock_values(self):
        self.assertEqual(self.d828["elapsed_quarters"], "3")
        self.assertEqual(self.d828["dwell_quarters"], ["558"])
        self.assertEqual(self.d828["rates_bpm"], [60.0, 120.0, 90.0])
        self.assertEqual(self.d828["cut_quarters"], ["3", "561"])
        self.assertEqual(self.d828["total_quarters"], "567")
        self.assertEqual(self.d828["meter_timeline"], [{"position_quarters": "0", "meter": [12, 8]}])
        self.assertEqual(self.d828["voice_quarters"], {
            "chant": "564", "pianoHaut": "564", "pianoBas": "564",
            "dynMidiPiano": "564", "SILENCE": "3",
        })
        self.assertEqual(self.d828["repeat_tremolo_blocks"], 165)
        self.assertEqual(self.d828["bar_checks_verified"], {
            "constant_meter_directives": 1,
            "body_full_12_8_bars": 94,
            "tempo_change_bar_indices": [0, 93],
            "final_regime_bars": 1,
            "silence_pickup_quarters": "3",
            "voice_totals_whole_bars": 4,
        })

    def test_d828_rejects_tampered_source_and_record(self):
        source = EXT / self.entry["source_file"]
        original = source.read_text()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "SchubertF-D828_DieJungeNonne.ly"
            path.write_text(original)
            bad = deepcopy(self.record)
            bad["source_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                verify_d828(path, bad)
            changed = original.replace("\\tempo 4=120", "\\tempo 4=121", 1)
            path.write_text(changed)
            bad = deepcopy(self.record)
            bad["source_sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_d828(path, bad)
            changed = original.replace("TIME = { \\time 12/8 }", "TIME = { \\time 4/4 }", 1)
            path.write_text(changed)
            bad = deepcopy(self.record)
            bad["source_sha256"] = hashlib.sha256(changed.encode()).hexdigest()
            with self.assertRaises(ValueError):
                verify_d828(path, bad)
            path.write_text(original)
            bad = deepcopy(self.record)
            bad["expected"] = dict(bad["expected"], total_quarters="568")
            with self.assertRaises(ValueError):
                verify_d828(path, bad)

    def test_extended_grammar_primitives(self):
        self.assertEqual(
            measure_voice("\\repeat tremolo 6 { <lab, do>16 fa' }", strip_outer_declaration=False)["quarters"],
            Fraction(3),
        )
        self.assertEqual(
            measure_voice("#(BogenKurve 5 #f) c4 #(Text 1 2 #t) d4", strip_outer_declaration=False)["quarters"],
            2,
        )
        self.assertEqual(
            measure_voice("\\grace es c4 \\grace c8 d4", strip_outer_declaration=False)["quarters"],
            2,
        )
        self.assertEqual(measure_voice("reb!2.", strip_outer_declaration=False)["quarters"], 3)
        self.assertEqual(measure_voice("dod4 reb sib la", strip_outer_declaration=False)["quarters"], 4)
        self.assertEqual(
            measure_voice("c8 << { des } { s16 c8 } >>", strip_outer_declaration=False)["quarters"],
            1,
        )
        self.assertEqual(
            measure_voice("\\times 2/3 { c8 << { des } { s16 } >> }", strip_outer_declaration=False)["quarters"],
            Fraction(2, 3),
        )
        self.assertEqual(
            measure_voice("<< { c4 d4 } \\\\ { e2 } >>", strip_outer_declaration=False)["quarters"],
            2,
        )

    def test_chopin_probes_parse_exactly_but_stay_blocked(self):
        self.assertEqual(len(self.probes), 4)
        self.assertEqual({p["mutopia_pid"] for p in self.probes}, {"757"})
        self.assertTrue(all(not p["verified"] for p in self.probes))
        self.assertTrue(all(p["proof_status"] == "still_unsupported_no_registered_proof" for p in self.probes))
        for probe in self.probes:
            self.assertEqual(set(probe["voice_quarters"].values()), {"277"})
            self.assertEqual(len(probe["source_tempo_events"]), 15)
            last = probe["source_tempo_events"][-1]
            self.assertEqual(last["half_bpm"], 50)
            self.assertEqual(last["position_quarters"], "269")
            penultimate = probe["source_tempo_events"][-2]
            self.assertEqual(penultimate["half_bpm"], 10)
            self.assertEqual(penultimate["position_quarters"], "806/3")
            self.assertIn("268.578125", probe["blocker"])
        by_id = {p["work_id"]: p for p in self.probes}
        self.assertEqual(by_id["letter-chopin-25-02-wfp"]["absent_macros"], ["pedal"])
        self.assertEqual(by_id["a4-chopin-25-02-wfp"]["absent_macros"], [])

    def test_extension_entry_points_are_deterministic(self):
        source = EXT / self.entry["source_file"]
        first = verify_d828(source, self.record)
        second = verify_d828(source, self.record)
        self.assertEqual(first, second)
        again = verify_extension_registry(REGISTRY, EXT)
        self.assertEqual(self.receipt, again)

    def test_chopin_probe_rejects_tampered_source(self):
        record = self.registry["diagnostic_probes"][0]
        source = EXT / record["source_file"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / record["source_file"]
            path.write_text(source.read_text())
            bad = deepcopy(record)
            bad["source_sha256"] = "0" * 64
            from coupled_midi.meter_change_extension import probe_chopin_25_2
            with self.assertRaises(ValueError):
                probe_chopin_25_2(path, bad)


if __name__ == "__main__":
    unittest.main()
