"""Portable tests for genuine tempo changes, synthesis, and HTML escaping."""
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import wave

from audition import Timeline, local_url, tick_seconds, write_listening_page, write_wav


def score_with_notes(*notes):
    return SimpleNamespace(
        ppq=480,
        end=960,
        notes=notes,
        tempos=(SimpleNamespace(tick=0, us_per_quarter=500_000),
                SimpleNamespace(tick=480, us_per_quarter=1_000_000)),
    )


def note(pitch, start, stop):
    return SimpleNamespace(pitch=pitch, start=start, stop=stop, velocity=80)


class AuditionTests(unittest.TestCase):
    def test_piecewise_tempo(self):
        score = score_with_notes()
        timeline = Timeline.from_score(score)
        self.assertAlmostEqual(timeline.time(240), 0.25)
        self.assertAlmostEqual(timeline.time(480), 0.5)
        self.assertAlmostEqual(tick_seconds(score, 720), 1.0)
        self.assertAlmostEqual(timeline.time(960), 1.5)

    def test_polyphony_and_elapsed_duration(self):
        first = note(60, 0, 840)
        second = note(67, 480, 720)
        with TemporaryDirectory() as root:
            mono = Path(root) / "solo.wav"
            poly = Path(root) / "overlap.wav"
            for score, path in ((score_with_notes(first), mono), (score_with_notes(first, second), poly)):
                write_wav(path, score, rate=8000)
            with wave.open(str(poly)) as reader:
                self.assertEqual((reader.getnchannels(), reader.getsampwidth()), (2, 2))
                self.assertEqual(reader.getnframes(), 13280)
                mixture = array("h", reader.readframes(reader.getnframes()))
            with wave.open(str(mono)) as reader:
                solo = array("h", reader.readframes(reader.getnframes()))
            self.assertEqual(mixture[:8000], solo[:8000])
            self.assertNotEqual(mixture[8000:12000], solo[8000:12000])
            self.assertTrue(any(mixture[8000:12000]))

    def test_listening_links_are_relative_and_html_safe(self):
        with TemporaryDirectory() as root:
            page = Path(root) / "listen.html"
            variants = {kind: {"audio": f"trial one/{kind}.wav", "midi": f"trial one/{kind}.mid"}
                        for kind in ("original", "observed", "recovered")}
            write_listening_page(page, [{"title": "<Test>", "attribution": "A & B", "variants": variants,
                                        "source_url": "javascript:unexpected()"}])
            html = page.read_text()
        self.assertIn("&lt;Test&gt;", html)
        self.assertIn("A &amp; B", html)
        self.assertNotIn("javascript:", html)
        self.assertIn('src="trial%20one/recovered.wav"', html)
        self.assertIn('href="trial%20one/recovered.mid"', html)
        self.assertEqual(html.count("<audio "), 3)
        for bad in ("https://example.test/music.mid", "../work.mid", "/work.mid"):
            with self.assertRaises(ValueError):
                local_url(bad)


if __name__ == "__main__":
    unittest.main()
