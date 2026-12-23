"""Compatibility entry point with updated figure inventory size."""

from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor"), str(ROOT)]
from gnn_research import test_integration as previous


class PublicationIntegration(previous.PublicationIntegration):
    def test_all_registered_images(self):
        figures = list((ROOT / "docs/manuscript/figures").glob("*.png"))
        self.assertEqual(len(figures), 12 if (ROOT / "domain.json").exists() else 8)
        for f in figures:
            png = f.read_bytes()
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", png[16:24])
            self.assertGreaterEqual(w, 1800, f.name)
            self.assertGreaterEqual(h, 650, f.name)


if __name__ == "__main__":
    unittest.main()
