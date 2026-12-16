"""Exercise the exported GNN representation, finite channels and manuscript graph."""

import json
import sys
import unittest
from pathlib import Path
import subprocess
import re
from scripts.integration import action_first, channel, law, ROOT, parse, graph


class PublicationIntegration(unittest.TestCase):
    def test_locked_bridge_and_all_models(self):
        subprocess.run([sys.executable, "-I", "-S", "scripts/integration.py"], cwd=ROOT, check=True)
        receipt = json.loads((ROOT / "evidence/integration.json").read_bytes())
        self.assertEqual(len(receipt["files"]), 4 if (ROOT / "reference.py").exists() else 0)

    def test_edge_cases(self):
        self.assertEqual(channel([0, 1], [[1, 0], [0, 1]])["information_nats"], 0)
        import math

        self.assertAlmostEqual(
            channel([0.5, 0.5], [[1, 0, 0], [0, 1, 0]])["information_nats"], math.log(2)
        )
        self.assertIsNone(channel([0.5, 0.5], [[1, 0], [1, 0]])["posterior"][1])
        for bad in ([1, -0.1], [0.2, 0.3], [True, False], [float("nan")], []):
            with self.assertRaises(ValueError):
                law(bad)
        with self.assertRaises(ValueError):
            channel([0.5, 0.5], [[1], [0.4, 0.6]])

    def test_transposition(self):
        tensor = [[[100 * i + 10 * j + k for k in range(3)] for j in range(2)] for i in range(3)]
        result = action_first(tensor)
        for k in range(3):
            for i in range(3):
                self.assertEqual(result[k][i], [100 * i + k, 100 * i + 10 + k])
        with self.assertRaises(ValueError):
            action_first([[[1], [1]]])

    def test_formal_references(self):
        root = ROOT / "docs/manuscript"
        text = "\n".join(p.read_text() for p in sorted(root.glob("0*.md")))
        ids = re.findall(r"\#((?:def|lem|prop|thm|cor|claim|ex|rem|ax|eq|fig|tbl):[\w-]+)", text)
        refs = set(
            re.findall(r"@((?:def|lem|prop|thm|cor|claim|ex|rem|ax|eq|fig|tbl):[\w-]+)", text)
        )
        self.assertEqual(len(ids), len(set(ids)), ids)
        self.assertFalse(refs - set(ids), refs - set(ids))
        self.assertTrue(any(x.startswith("def:") for x in refs))
        self.assertTrue(any(x.startswith(("prop:", "thm:", "ex:", "lem:")) for x in refs))
        self.assertFalse(re.search(r"\\(?:tag|nonumber|notag)\b", text))
        self.assertTrue((ROOT / "docs/claims.md").exists())
        self.assertGreater(len((ROOT / "docs/claims.md").read_text()), 300)

    def test_all_registered_images(self):
        from struct import unpack

        for f in (ROOT / "docs/manuscript/figures").glob("*.png"):
            png = f.read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            w, h = unpack(">II", png[16:24])
            self.assertGreaterEqual(w, 1800)
            self.assertGreaterEqual(h, 650)
        self.assertEqual(len(list((ROOT / "docs/manuscript/figures").glob("*.png"))), 8 + int((ROOT / "domain.json").exists()))
