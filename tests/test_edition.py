"""Compatibility entry point with upgraded presentation inventory checks."""

from pathlib import Path
import json
import math
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor"), str(ROOT)]
from gnn_research import test_edition as previous

PAPER = ROOT / "docs/manuscript"


class ManuscriptTests(previous.ManuscriptTests):
    def test_publication_inputs(self):
        pilot = json.loads((ROOT / "evidence/pilot.json").read_text())
        rows = json.loads((PAPER / "figures/figure_registry.json").read_text())[
            "figures"
        ]
        labels = [row["label"] for row in rows]
        self.assertEqual(
            labels,
            [
                "fig:panel1",
                "fig:panel2",
                "fig:panel3",
                "fig:panel4",
                "fig:panel5",
                "fig:panel6",
                "fig:panel7",
                "fig:paired",
                "fig:design",
                "fig:sensitivity",
                "fig:replication",
            ],
        )
        by_file = {row["filename"]: row for row in rows}
        self.assertEqual(by_file["paired.png"]["label"], "fig:paired")
        text = (PAPER / "04_discussion.md").read_text()
        for field in (
            by_file["paired.png"]["label"],
            by_file["paired.png"]["caption"],
            by_file["paired.png"]["metadata"]["alt_text"],
        ):
            self.assertIn(field, text)
        self.assertEqual(len(pilot["panels"]), 4)
        extra = json.loads((ROOT / "evidence/robustness.json").read_text())
        extension = json.loads((ROOT / "evidence/extension.json").read_text())
        for i, row in enumerate(rows):
            self.assertGreater(
                (PAPER / "figures" / row["filename"]).stat().st_size, 3000
            )
            if i < 4:
                chapter = PAPER / f"00{chr(97 + i)}_plate.md"
            elif i < 6:
                chapter = PAPER / "03_results.md"
            elif i == 6:
                chapter = PAPER / "05_reproducibility.md"
            elif i == 7:
                chapter = PAPER / "04_discussion.md"
            elif i == 8:
                chapter = PAPER / "02_methods.md"
            else:
                chapter = PAPER / "03_results.md"
            source = chapter.read_text()
            self.assertIn(row["label"], source)
            self.assertIn(row["caption"], source)
            self.assertIn(row["metadata"]["alt_text"], source)
        for panel in pilot["panels"]:
            self.assertEqual(len(panel["labels"]), len(panel["values"]))
            self.assertTrue(panel["values"])
            self.assertTrue(
                all(
                    type(n) in (int, float) and math.isfinite(n)
                    for n in panel["values"]
                )
            )
        self.assertTrue(extra["panel"]["values"])
        self.assertTrue(extension["plot"]["values"])
        self.assertTrue((PAPER / "figures/cover.png").is_file())


if __name__ == "__main__":
    unittest.main()
