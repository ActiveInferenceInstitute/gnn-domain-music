"""Source-only checks for the independent research edition."""

import json
import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "docs/manuscript"


class ManuscriptTests(unittest.TestCase):
    def test_followup_recomputes(self) -> None:
        from scripts.robustness import recompute

        current = recompute()
        expected = (ROOT / "evidence/robustness.json").read_bytes()
        self.assertEqual(current, expected, "Follow-up changed. Review sh run.sh robustness and the evidence diff.")

    def test_publication_inputs(self) -> None:
        pilot = json.loads((ROOT / "evidence/pilot.json").read_text())
        rows = json.loads((PAPER / "figures/figure_registry.json").read_text())[
            "figures"
        ]
        from .publication import comparison
        held = comparison(json.loads((ROOT / "evidence/generative.json").read_bytes()))
        if (ROOT/"domain.json").exists():
            paired = rows.pop()
            self.assertEqual(paired["filename"],"paired.png")
            text = (PAPER/"04_discussion.md").read_text()
            for field in (paired["label"],paired["caption"],paired["metadata"]["alt_text"]):
                self.assertIn(field,text)
        self.assertEqual(len(rows), 7)
        self.assertEqual(len(pilot["panels"]), 4)
        extra = json.loads((ROOT / "evidence/robustness.json").read_text())
        for i, (panel, row) in enumerate(
            zip(pilot["panels"] + [extra["panel"], json.loads((ROOT / "evidence/extension.json").read_text())["plot"], held], rows, strict=True), 1
        ):
            self.assertEqual(len(panel["labels"]), len(panel["values"]))
            self.assertTrue(panel["values"])
            self.assertTrue(
                all(
                    type(n) in (int, float) and math.isfinite(n)
                    for n in panel["values"]
                )
            )
            self.assertEqual(
                panel["caption"].strip().replace("\n", " "), row["caption"]
            )
            self.assertGreater(
                (PAPER / "figures" / row["filename"]).stat().st_size, 3000
            )
            chapter = (
                PAPER / ("00" + chr(96 + i) + "_plate.md" if i < 5 else "03_results.md" if i < 7 else "05_reproducibility.md")
            ).read_text()
            self.assertIn(row["label"], chapter)
            self.assertIn(row["caption"], chapter)
            self.assertIn(row["metadata"]["alt_text"], chapter)
        self.assertTrue((PAPER / "figures/cover.png").is_file())

    def test_followup_evidence_and_exhibit(self) -> None:
        extra = json.loads((ROOT / "evidence/robustness.json").read_text())
        for key in ("question", "finding", "limitation"):
            self.assertGreater(len(extra[key].strip()), 12)
        registry = json.loads((ROOT / "data/measurements.json").read_text())
        self.assertEqual(registry["inputs"]["evidence/robustness.json"]["data"], extra)
        self.assertEqual((PAPER / "03_results.md").read_text().count("#fig:panel5"), 1)
        self.assertTrue((ROOT / "scripts/robustness.py").is_file())
        self.assertEqual(
            len(
                json.loads((ROOT / "scripts/edition.json").read_text())[
                    "interpretation"
                ]
            ),
            4,
        )

    def test_chapters_and_references(self) -> None:
        files = sorted(PAPER.glob("[0-9][0-9]_*.md"))
        self.assertEqual([p.name[:2] for p in files], [f"{n:02d}" for n in range(6)])
        body = "\n".join(path.read_text() for path in files)
        self.assertIn("Daniel Ari Friedman", (PAPER / "config.yaml").read_text())
        self.assertIn("AI assistance", body)
        self.assertNotRegex(body, r"\{\{[A-Z][A-Z0-9_]*\}\}")
        keys = set(
            re.findall(r"@\w+\s*\{\s*([^,\s]+)", (PAPER / "references.bib").read_text())
        )
        citations = set(re.findall(r"(?<!\w)@([a-zA-Z][\w-]*)(?![\w:-])", body))
        self.assertTrue(keys & citations)
        self.assertFalse(citations - keys, citations - keys)

    def test_local_domain_digest(self) -> None:
        from hashlib import sha256

        if not (ROOT / "reference.py").exists():
            self.assertTrue(
                (ROOT / "dispatch.py").is_file() or (ROOT / "benchmark.py").is_file()
            )
            return
        records = json.loads((ROOT / "models/domain-reader.json").read_text())
        self.assertTrue(records)
        for record in records:
            source = ROOT / record["file"]
            self.assertEqual(
                sha256(source.read_bytes()).hexdigest(), record["source_sha256"]
            )
            self.assertTrue(record["axes"])
            self.assertGreater(record["edge_count"], 0)

    def test_registered_measurement_inputs(self) -> None:
        from hashlib import sha256

        registry = json.loads((ROOT / "data/measurements.json").read_text())
        self.assertIn("evidence/pilot.json", registry["inputs"])
        for name, value in registry["inputs"].items():
            source = ROOT / name
            self.assertTrue(source.resolve().is_relative_to(ROOT))
            self.assertEqual(
                sha256(source.read_bytes()).hexdigest(), value["sha256"], name
            )
            self.assertEqual(json.loads(source.read_bytes()), value["data"], name)
