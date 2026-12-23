"""Check portable playback paths, evidence escaping, and MIDI downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.listen import TAKES, write_page
from real_midi.audition import write_listening_page


def entry():
    variants = {
        role: {"audio": f"piece one/{role}.wav", "midi": f"piece one/{role}.mid"}
        for role, _ in TAKES
    }
    return {
        "title": 'Adagio <special> "take"',
        "attribution": "Composer & arranger",
        "source_url": "https://example.test/score?work=1&edition=2",
        "summary": "Held-out recovery & editable comparisons.",
        "variants": variants,
    }


class ListeningTests(unittest.TestCase):
    def test_all_takes_are_labeled_and_have_local_downloads(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "listen.html"
            write_page(output, [entry(), entry()])
            html = output.read_text(encoding="utf-8")
        self.assertEqual(html.count("<audio "), 8)
        self.assertEqual(html.count(" download "), 8)
        for role, label in TAKES:
            self.assertIn(f'src="piece%20one/{role}.wav"', html)
            self.assertIn(f'href="piece%20one/{role}.mid"', html)
            self.assertIn(f">{label}</h3>", html)
        self.assertIn('aria-labelledby="work-2 take-2-coupled"', html)
        self.assertIn("other.pause()", html)
        self.assertIn("Adagio &lt;special&gt; &quot;take&quot;", html)
        self.assertIn("Composer &amp; arranger", html)
        self.assertIn("Held-out recovery &amp; editable comparisons.", html)
        self.assertIn("score?work=1&amp;edition=2", html)

    def test_unsafe_sources_are_not_rendered(self):
        for uri in ("javascript:surprise()", "https://[", "//example.test"):
            payload = entry()
            payload["source_url"] = uri
            with self.subTest(uri=uri), TemporaryDirectory() as directory:
                output = Path(directory) / "listen.html"
                write_page(output, [payload])
                self.assertNotIn("Score and source", output.read_text(encoding="utf-8"))

    def test_assets_cannot_escape_the_local_bundle(self):
        for uri in ("/abs/track.mid", "//example.test/track.mid", "../track.mid",
                    "https://example.test/track.mid", "nested\\track.mid"):
            payload = entry()
            payload["variants"]["baseline"]["midi"] = uri
            with self.subTest(uri=uri), TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    write_page(Path(directory) / "listen.html", [payload])

    def test_legacy_listener_still_uses_its_original_three_takes(self):
        payload = entry()
        variants = payload["variants"]
        variants["recovered"] = variants.pop("coupled")
        del variants["baseline"]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "listen.html"
            write_listening_page(output, [payload])
            html = output.read_text(encoding="utf-8")
        self.assertEqual(html.count("<audio "), 3)
        self.assertIn("After inference", html)


if __name__ == "__main__":
    unittest.main()
