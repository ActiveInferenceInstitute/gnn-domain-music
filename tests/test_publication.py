"""Keep historical evidence and verify the preprint metadata at release."""

from pathlib import Path
import hashlib
import json
import re
import struct
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor"), str(ROOT / "packages"), str(ROOT)]
from gnn_research import test_publication as previous

PAPER = ROOT / "docs/manuscript"
EXPECTED_FIGURES = [
    ("fig:panel1", "panel-1.png"),
    ("fig:panel2", "panel-2.png"),
    ("fig:panel3", "panel-3.png"),
    ("fig:panel4", "panel-4.png"),
    ("fig:panel5", "panel-5.png"),
    ("fig:panel6", "panel-6.png"),
    ("fig:panel7", "panel-7.png"),
    ("fig:paired", "paired.png"),
    ("fig:design", "design-flow.png"),
    ("fig:sensitivity", "sensitivity.png"),
    ("fig:replication", "replication.png"),
]


class PublicationTests(previous.PublicationTests):
    def test_unreleased_author_metadata(self):
        """Compare the historical reservation with the final DOI and byline."""
        r = json.loads((ROOT / "docs/manuscript/reservation.json").read_bytes())
        self.assertFalse(r["submitted"])
        self.assertEqual(r["file_count"], 0)
        self.assertEqual(
            r["title"], json.loads((ROOT / "evidence/pilot.json").read_bytes())["title"]
        )
        self.assertEqual(r["doi"], "10.5281/zenodo." + str(r["deposition_id"]))
        self.assertEqual(
            r["doi"], json.loads((ROOT / "publication.json").read_bytes())["doi"]
        )
        text = (ROOT / "docs/manuscript/config.yaml").read_text()
        for line in [
            "email: daniel@activeinference.institute",
            "orcid: 0000-0001-6232-9096",
            "release_status: published",
            "doi: " + r["doi"],
        ]:
            self.assertIn(line, text)
        self.assertNotIn("(reserved)", text)
        self.assertNotIn("doi_status:", text)

    def test_citation(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        x = json.loads((ROOT / "publication.json").read_bytes())
        self.assertEqual(project["version"], x["version"])
        for key in ["doi", "version", "title"]:
            self.assertIn(x[key], (ROOT / "CITATION.cff").read_text())
        self.assertEqual(
            (ROOT / "README.md").read_text().splitlines()[0], "# " + x["title"]
        )

    def test_sensitivity_bindings(self):
        data = json.loads((ROOT / "data/measurements.json").read_bytes())
        self.assertIn("exploratory/margins.json", data["exploratory_sources"])
        for k, v in data["exploratory_sources"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / k).read_bytes()).hexdigest(), v["sha256"]
            )
            self.assertEqual(json.loads((ROOT / k).read_bytes()), v["data"])
        if (ROOT / "domain.json").exists():
            for k in ("primary", "second"):
                x = json.loads((ROOT / "exploratory" / (k + ".json")).read_bytes())
                old = json.loads(
                    (ROOT / "evidence" / ("public-" + k + ".json")).read_bytes()
                )
                self.assertEqual(x["labels"], old["labels"])
                self.assertTrue(x["exploratory"])
                self.assertFalse(x["smoke"])
                self.assertEqual(x["n"], 512)
                self.assertEqual(len(x["levels"]) * 2, len(x["cells"]))
                for i, name in ((0, "stress"), (len(x["levels"]) - 1, "restored")):
                    self.assertEqual(
                        x["cells"][i]["gain"], old["phases"][name]["summary"]["gain"]
                    )

    def test_component_bindings(self):
        for p, h in json.loads((ROOT / "publication.json").read_bytes())[
            "components"
        ].items():
            self.assertEqual(hashlib.sha256((ROOT / p).read_bytes()).hexdigest(), h, p)

    def test_formal_blocks_and_equations(self):
        files = sorted(PAPER.glob("[0-9][0-9]_*.md"))
        text = "\n".join(path.read_text(encoding="utf-8") for path in files)
        div_lines = [line for line in text.splitlines() if line.startswith("::: {")]
        self.assertGreaterEqual(len(div_lines), 6)
        for line in div_lines:
            self.assertRegex(
                line,
                r'^::: \{\.(?:definition|proposition|theorem|lemma|corollary|remark|axiom|claim|example) '
                r'#(?:def|prop|thm|lem|cor|rem|ax|claim|ex):[A-Za-z0-9_-]+ title="[^"]+"\}$',
            )
        blocks = re.findall(
            r'::: \{\.\w+ #((?:def|prop|thm|lem|cor|rem|ax|claim|ex):[A-Za-z0-9_-]+) title="([^"]+)"\}',
            text,
        )
        self.assertGreaterEqual(len(blocks), 6)
        for label, title in blocks:
            self.assertTrue(title.strip())
            self.assertTrue(f"[@{label}]" in text, label)
        self.assertNotRegex(
            text,
            r"\b(?:Definition|Proposition|Theorem|Lemma|Corollary|Example|Remark|Axiom|Claim)\s+\d+\b",
        )
        from scripts.number_equations import prepare

        keys = prepare()
        self.assertGreaterEqual(len(keys), len(files) + 8)
        display_keys = re.findall(r"\$\$ \{#eq:([A-Za-z0-9_-]+)\}", text)
        self.assertEqual(display_keys, keys)
        for key in keys:
            self.assertTrue(f"[@eq:{key}]" in text, key)
        self.assertFalse(re.search(r"\\tag\{|\\nonumber|\\notag", text))

    def test_figure_inventory_and_cover_metadata(self):
        registry = json.loads((PAPER / "figures/figure_registry.json").read_bytes())
        rows = registry["figures"]
        self.assertEqual(
            [(row["label"], row["filename"]) for row in rows], EXPECTED_FIGURES
        )
        files = sorted(PAPER.glob("0*.md"))
        text = "\n".join(path.read_text(encoding="utf-8") for path in files)
        for row in rows:
            path = PAPER / "figures" / row["filename"]
            self.assertTrue(path.is_file(), row["filename"])
            self.assertGreater(path.stat().st_size, 3000)
            png = path.read_bytes()
            width, height = struct.unpack(">II", png[16:24])
            self.assertGreaterEqual(width, 1800, row["filename"])
            self.assertGreaterEqual(height, 650, row["filename"])
            self.assertEqual(row["generated_by"], "scripts/illustrate.py")
            self.assertGreater(len(row["caption"].strip()), 40)
            self.assertGreater(len(row["metadata"]["alt_text"].strip()), 60)
            self.assertTrue(row["label"] in text, row["label"])
            self.assertTrue(row["caption"] in text, row["label"])
            self.assertTrue(row["metadata"]["alt_text"] in text, row["label"])
            self.assertTrue(f"[@{row['label']}]" in text, row["label"])
        publication = json.loads((ROOT / "publication.json").read_bytes())
        config = (PAPER / "config.yaml").read_text(encoding="utf-8")
        match = re.search(r"  cover:\n    image: docs/manuscript/figures/cover\.png\n    alt: (.+)\n", config)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), publication["alt"])
        self.assertIn("Graphical abstract", publication["alt"])
        for plate in ("00a_plate.md", "00b_plate.md", "00c_plate.md", "00d_plate.md"):
            src = (PAPER / plate).read_text(encoding="utf-8")
            self.assertEqual(src.count("#fig:"), 1)
            self.assertIn("figures/panel-", src)
        cover = (PAPER / "figures/cover.png").read_bytes()
        width, height = struct.unpack(">II", cover[16:24])
        self.assertGreaterEqual(width, 1800)
        self.assertGreaterEqual(height, 650)


if __name__ == "__main__":
    unittest.main()
