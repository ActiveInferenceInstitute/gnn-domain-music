import json
from unittest import TestCase

from scripts.domain_check import ROOT, recompute


class DelayedCueTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = recompute()
        cls.cells = json.loads(cls.record)["measures"]["cells"]

    def test_no_delivery_has_no_cue_effect(self):
        no_delivery = [cell for cell in self.cells if cell["delay_ms"] == 20000]
        self.assertEqual(len(no_delivery), 2)
        for cell in no_delivery:
            self.assertEqual(cell["events_delivered"], 0)
            self.assertEqual(cell["frames_with_changed_forecasts"], 0)
            for row in cell["worlds"]:
                self.assertIsNone(row["mean_event_age_beats"])
                self.assertTrue(all(value == 0 for value in row["delta"].values()))

    def test_delivery_and_pairing(self):
        for voices in (2, 4):
            cells = [cell for cell in self.cells if cell["voices"] == voices]
            delivered = [cell["events_delivered"] for cell in cells]
            self.assertEqual(delivered, sorted(delivered, reverse=True))
            self.assertGreater(cells[0]["frames_with_changed_forecasts"], 0)
            for cell in cells:
                self.assertEqual([row["seed"] for row in cell["worlds"]], list(range(320, 352)))

    def test_record_reproduces(self):
        self.assertEqual(self.record, (ROOT / "evidence/domain-check.json").read_bytes())
