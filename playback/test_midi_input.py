"""Coverage of the score-aligned SMF cue adapter."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from midi_input import read_cues
from render import arrange, write_midi
from run import HERE, load_gnn

try:
    import mido
except ModuleNotFoundError:
    mido = None


@unittest.skipIf(mido is None, "optional MIDI input dependency")
class MidiInputTests(unittest.TestCase):
    def setUp(self):
        self.harmony, self.groove = [
            load_gnn(HERE / "models" / f"{name}.gnn.md")
            for name in ("harmony", "groove")
        ]
        self.melody = {"parameters": {"labels": ["low", "high"]}, "playback": {"pitches": [65, 72]}}

    def test_roundtrip_including_trailing_silence(self):
        score = arrange(self.harmony["playback"], self.groove["playback"],
                        [0, 1, 2, 3, None], [0, 1, 2, None, None])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "roundtrip.mid"
            write_midi(path, score)
            cues = read_cues(path, self.harmony, self.groove)
        self.assertEqual(cues, {"harmony": ["Cmaj7", "Am7", "Fmaj7", "G7", None],
                                "groove": ["straight", "swing", "laid-back", None, None]})

    def test_other_ppq_and_muted_and_unknown_channels(self):
        score = mido.MidiFile(type=0, ticks_per_beat=240)
        track = score.add_track()
        track.append(mido.Message("note_on", channel=2, note=65, velocity=70))
        track.append(mido.Message("note_on", channel=2, note=72, velocity=0))
        track.append(mido.Message("note_on", channel=5, note=36, velocity=30))
        track.append(mido.Message("note_on", channel=9, note=42, velocity=60, time=158))
        track.append(mido.MetaMessage("set_tempo", tempo=650000, time=2))
        track.append(mido.Message("note_on", channel=2, note=72, velocity=70, time=800))
        track.append(mido.MetaMessage("end_of_track", time=960))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.mid"
            score.save(path)
            cues = read_cues(path, self.harmony, self.groove, self.melody)
        self.assertEqual(cues, {"harmony": [None, None], "groove": ["swing", None],
                                "melody": ["low", "high"]})

    def test_unrecognized_and_ambiguous_cues(self):
        score = mido.MidiFile(type=0)
        track = score.add_track()
        track.append(mido.Message("note_on", channel=1, note=61, velocity=60))
        track.append(mido.Message("note_on", channel=9, note=36, velocity=60))
        track.append(mido.Message("note_on", channel=2, note=65, velocity=60))
        track.append(mido.Message("note_on", channel=2, note=72, velocity=60))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ambiguous.mid"
            score.save(path)
            cues = read_cues(path, self.harmony, self.groove, self.melody)
        self.assertEqual(cues, {name: [None] for name in ("harmony", "groove", "melody")})

    def test_invalid_midi_timing_and_meter(self):
        for kind, division, numerator, expected in (
            (2, 480, 4, "type 0 or 1"),
            (1, -1, 4, "PPQ"),
            (1, 480, 3, "fixed 4/4"),
        ):
            with self.subTest(kind=kind, division=division, numerator=numerator):
                score = mido.MidiFile(type=kind, ticks_per_beat=division)
                track = score.add_track()
                track.append(mido.MetaMessage("time_signature", numerator=numerator))
                with TemporaryDirectory() as folder:
                    path = Path(folder) / "invalid.mid"
                    score.save(path)
                    with self.assertRaisesRegex(ValueError, expected):
                        read_cues(path, self.harmony, self.groove)


if __name__ == "__main__":
    unittest.main()
