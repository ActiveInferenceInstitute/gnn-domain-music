"""Independent tests of the data and the authoring interface."""
import json
import unittest
from pathlib import Path

from scripts.number_equations import label, prepare
from scripts.model_study import recompute

ROOT = Path(__file__).resolve().parents[2]


class PublicationTests(unittest.TestCase):
    def test_model_study_regenerates(self):
        raw = (ROOT / "evidence/model-study.json").read_bytes()
        self.assertEqual(recompute(), raw)
        model = json.loads(raw)
        for key in ("question", "finding", "limitation"):
            self.assertGreater(len(model[key].strip()), 16)
        record = json.loads((ROOT / "data/measurements.json").read_bytes())
        self.assertEqual(record["inputs"]["evidence/model-study.json"]["data"], model)

    def test_labels_follow_reading_order_without_rewriting_numbers(self):
        labels = prepare()
        self.assertGreaterEqual(len(labels), 2)
        self.assertEqual(len(labels), len(set(labels)))
        known = []
        a = label("$$\nx=1\n$$", known)
        mixed = "$$\ny=0\n$$\n\n" + a
        reordered = []
        text = label(mixed, reordered)
        self.assertEqual(known[0], reordered[1])
        self.assertEqual(label(text, []), text)
        with self.assertRaises(ValueError):
            label(a + "\n\n" + a, [])
        with self.assertRaises(ValueError):
            label("$$\nx=2\\tag{7}\n$$", [])
        with self.assertRaises(ValueError):
            label("$$\nx=2", [])

    def test_unreleased_author_metadata(self):
        text = (ROOT / "docs/manuscript/config.yaml").read_text()
        self.assertIn("email: daniel@activeinference.institute", text)
        self.assertIn("orcid: 0000-0001-6232-9096", text)
        self.assertIn("release_status: unreleased", text)
        receipt = json.loads((ROOT / "docs/manuscript/reservation.json").read_bytes())
        self.assertFalse(receipt["submitted"])
        self.assertEqual(receipt["file_count"], 0)
        self.assertEqual(receipt["title"], json.loads((ROOT / "evidence/pilot.json").read_bytes())["title"])
        self.assertEqual(receipt["doi"], "10.5281/zenodo." + str(receipt["deposition_id"]))
        self.assertIn("doi_status: " + receipt["doi"] + " (reserved)", text)
        self.assertNotIn("\n  doi: ", text)
