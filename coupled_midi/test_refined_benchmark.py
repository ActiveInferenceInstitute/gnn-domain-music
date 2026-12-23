"""Regression checks for the fresh three-method comparison protocol."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from coupled_midi.refined_benchmark import require_fresh, verify_freeze
from coupled_midi.refined_listen import TAKES, write_page
from real_midi.study import sha


class RefinedBenchmarkTests(unittest.TestCase):
    def test_corresponding_work_with_new_bytes_is_not_fresh(self):
        earlier = [{"id": "old", "sha256": "a", "source_page": "https://example.com/score"}]
        with self.assertRaisesRegex(ValueError, "source_page"):
            require_fresh([{"id": "different", "sha256": "b", "source_page": "https://example.com/score"}], earlier)
        with self.assertRaisesRegex(ValueError, "sha256"):
            require_fresh([{"id": "different", "sha256": "a"}], earlier)
        require_fresh([{"id": "new", "sha256": "b", "source_page": "https://example.com/different"}], earlier)

    def test_freeze_detects_mutated_file_and_seed(self):
        with TemporaryDirectory() as folder, patch("coupled_midi.refined_benchmark.ROOT", Path(folder)):
            root = Path(folder)
            pinned = root / "model.gnn.md"
            pinned.write_text("first")
            manifest = root / "freeze.json"
            manifest.write_text(json.dumps({"sha256": {pinned.name: sha(pinned)}, "heldout_seeds": [11, 29, 47]}))
            self.assertEqual(verify_freeze(manifest, [pinned], (11, 29, 47))["sha256"], sha(manifest))
            with self.assertRaisesRegex(ValueError, "seed"):
                verify_freeze(manifest, [pinned], (11, 47, 29))
            pinned.write_text("second")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_freeze(manifest, [pinned], (11, 29, 47))

    def test_listening_page_contains_every_comparator_and_escapes_text(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "listen.html"
            variants = {key: {"midi": f"{key}.mid", "audio": f"{key}.wav"} for key, _ in TAKES}
            write_page(target, [{"title": "<All>", "attribution": "PD", "variants": variants}])
            html = target.read_text()
            self.assertEqual(html.count("<audio "), 5)
            self.assertEqual(html.count(" download "), 5)
            self.assertIn("&lt;All&gt;", html)
            self.assertIn("refined.mid", html)
            self.assertIn("coupled.mid", html)


if __name__ == "__main__":
    unittest.main()
