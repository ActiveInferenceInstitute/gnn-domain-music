"""Exercise score visibility, score provenance, and the optional anchor model."""

from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.matrix_dashboard import write_dashboard
from coupled_midi.score_matrix_view import prepare_score_trace
from coupled_midi.test_matrix_dashboard import entry, payload


def event_trace():
    return {
        "ppq": 480, "end_tick": 1440,
        "notes": [
            {"tick": 0, "end_tick": 480, "pitch": 55, "visible": True},
            {"tick": 480, "end_tick": 960, "pitch": 55, "visible": False},
            {"tick": 100, "end_tick": 800, "pitch": 64, "visible": True},
        ],
        "tempo_events": [{"tick": 480, "bpm": 67, "visible": False}],
        "meter_events": [{"tick": 0, "numerator": 4, "denominator": 4, "visible": True}],
        "pulse_evidence": [
            {"tick": 0, "observed_rate_bpm": 120.5, "phase_label": "Downbeat"},
            {"tick": 480, "observed_rate_bpm": None},
            {"tick": 960, "observed_rate_bpm": 67},
        ],
    }


class ScoreMatrixTests(unittest.TestCase):
    def test_embeds_score_trace_anchor_take_and_exact_visibility(self):
        sample = entry()
        sample["score_trace"] = "score.json"
        sample["engraving_url"] = "https://example.org/public-score.pdf"
        sample["source_score_url"] = "javascript:untrusted"
        sample["matrix_variants"] = {"anchor": deepcopy(sample["matrix_trace"])}
        sample["variants"]["anchor"] = deepcopy(sample["variants"]["gate"])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "score.json").write_text(json.dumps(event_trace()))
            path = folder / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            html = path.read_text()
            data = payload(html)
        self.assertEqual(data["takes"]["anchor"], "Anchor-cell recovery")
        self.assertIn("anchor", data["works"][0]["matrix_variants"])
        trace = data["works"][0]["score_trace"]
        self.assertEqual([note["tick"] for note in trace["notes"]], [0, 100, 480])
        self.assertFalse(trace["notes"][-1]["visible"])
        self.assertIsNone(trace["pulse_evidence"][1]["observed_rate_bpm"])
        self.assertIsNone(trace["source_score_url"])
        self.assertEqual(trace["engraving_url"], sample["engraving_url"])
        self.assertNotIn("score_trace", data["works"][1])
        self.assertIn("Masked reference fragment", html)

    def test_plateau_keeps_publisher_playback_order_on_its_own_model(self):
        sample = entry()
        sample["score_trace"] = event_trace()
        trace = sample["matrix_trace"]
        order = {"score_rate_order": [80, 68, 40], "score_rate_gap": [480, 960]}
        sample["matrix_variants"] = {"anchor": trace, "plateau": trace | order}
        sample["variants"]["plateau"] = {"audio": "plateau.mp3", "midi": "plateau.mid", "pulse_seconds": [0, 1.2, 2.6]}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [sample, entry()])
            html = path.read_text()
            data = payload(html)
            for rates in ([68], [80, 0, 40], [80, True, 40], [80, float("inf"), 40]):
                sample["matrix_variants"]["plateau"]["score_rate_order"] = rates
                with self.subTest(rates=rates), self.assertRaisesRegex(ValueError, "three to eight positive BPM values"):
                    write_dashboard(path, [sample])
            sample["matrix_variants"]["plateau"] |= order
            for gap in ([480, 480], [481, 960], [480, 960.1], [480]):
                sample["matrix_variants"]["plateau"]["score_rate_gap"] = gap
                with self.subTest(gap=gap), self.assertRaisesRegex(ValueError, "increasing score tick interval"):
                    write_dashboard(path, [sample])
        work = data["works"][0]
        self.assertEqual(data["takes"]["plateau"], "Intermediate-tempo recovery")
        self.assertIn('id="score-publisher-label" hidden', html)
        self.assertEqual(work["matrix_variants"]["plateau"], trace | order)
        self.assertIsNone(work["score_trace"]["pulse_evidence"][1]["observed_rate_bpm"])
        self.assertNotIn("score_rate_order", work["matrix_variants"]["anchor"])
        self.assertNotIn("plateau", data["works"][1]["variants"])

    def test_printed_notation_local_image_caption_and_legacy_absence(self):
        example = entry()
        example["score_trace"] = event_trace()
        example["engraving_page"] = "source pages/D935 page 8.png"
        example["engraving_caption"] = "D935/1 · page 8, cropped <system 4>"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dashboard.html"
            write_dashboard(path, [example, entry()])
            html = path.read_text()
        score = payload(html)["works"][0]["score_trace"]
        self.assertEqual(score["engraving_page"], "source%20pages/D935%20page%208.png")
        self.assertEqual(score["engraving_caption"], example["engraving_caption"])
        self.assertIn('<details id="score-engraving" hidden>', html)
        self.assertNotIn("<system 4>", html)
        self.assertNotIn("score_trace", payload(html)["works"][1])

    def test_rejects_remote_escaping_or_non_raster_engraving_pages(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for page in ("https://example.test/remote.png", "../external.png", "figure.svg"):
                with self.subTest(page=page), self.assertRaises(ValueError):
                    prepare_score_trace(event_trace(), root, [0, 480, 960], engraving_page=page)

    def test_score_pulse_evidence_must_match_exact_matrix_ticks(self):
        source = event_trace()
        source["pulse_evidence"][1]["tick"] = 481
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "exact matrix ticks"):
                prepare_score_trace(source, Path(temp), [0, 480, 960])

    def test_optional_note_evidence_is_kept_and_exactly_two_cells(self):
        source = event_trace()
        source["pulse_evidence"][1]["note_cells"] = [{"lane": "Pitch 55 · track 1 · channel 0", "values": [1, None]}]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            trace = prepare_score_trace(source, root, [0, 480, 960])
            self.assertEqual(trace["pulse_evidence"][1]["note_cells"][0]["values"], [1, None])
            for bad in ([1], [None, 3], [True, 0]):
                source["pulse_evidence"][1]["note_cells"][0]["values"] = bad
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "two cells"):
                    prepare_score_trace(source, root, [0, 480, 960])

    def test_rejects_invalid_score_media_and_note_intervals(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                prepare_score_trace("../external.json", root, [0, 480, 960])
            source = event_trace()
            source["notes"][0]["end_tick"] = 0
            with self.assertRaisesRegex(ValueError, "MIDI pitch and interval"):
                prepare_score_trace(source, root, [0, 480, 960])


if __name__ == "__main__":
    unittest.main()
