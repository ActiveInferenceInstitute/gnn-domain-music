"""Regression tests for exact PPQ timing and polyphonic MIDI adapters."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import mido
except ModuleNotFoundError:
    mido = None

from real_midi.score import Meter, Note, Score, Tempo, Track, excerpt, read_score, write_score


@unittest.skipIf(mido is None, "Requires optional Mido")
class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)

    def test_roundtrip_polyphony_maps_and_trailing_rest(self):
        expected = Score(
            ppq=960, end=2880,
            notes=(
                Note(0, 0, 60, 0, 700, 82),
                Note(0, 2, 60, 0, 1060, 70),
                Note(0, 0, 60, 240, 960, 98),
                Note(0, 0, 60, 960, 1200, 66),
                Note(1, 0, 60, 100, 1220, 90),
                Note(1, 0, 67, 400, 1220, 97),
            ),
            tempos=(Tempo(0, 500000), Tempo(740, 630000), Tempo(2490, 960000)),
            meters=(Meter(0, 3, 4), Meter(790, 6, 8)),
            tracks=(Track(0, "Upper", {0: 0, 2: 14}), Track(1, "Lower", {0: 32})),
        )
        first = self.path / "first.mid"
        second = self.path / "second.mid"
        write_score(first, expected)
        actual = read_score(first)
        self.assertEqual(expected, actual)
        write_score(second, actual)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(mido.MidiFile(first).type, 1)

    def test_type_zero_defaults_velocity_zero_and_active_note_at_end(self):
        source = self.path / "simple.mid"
        midi = mido.MidiFile(type=0, ticks_per_beat=480)
        track = midi.add_track()
        track.extend((
            mido.Message("program_change", program=75),
            mido.Message("note_on", note=48, velocity=88, time=70),
            mido.Message("program_change", program=20),
            mido.Message("note_on", note=60, velocity=95),
            mido.Message("note_on", note=48, velocity=0, time=430),
            mido.MetaMessage("end_of_track", time=460),
        ))
        midi.save(source)
        score = read_score(source)
        self.assertEqual(score.ppq, 480)
        self.assertEqual(score.end, 960)
        self.assertEqual(score.tempos, (Tempo(0, 500_000),))
        self.assertEqual(score.meters, (Meter(0, 4, 4),))
        self.assertEqual(score.tracks, (Track(0, "", {0: 75}),))
        self.assertEqual(score.notes, (Note(0, 0, 48, 70, 500, 88), Note(0, 0, 60, 70, 960, 95)))

    def test_same_tick_map_conflicts_use_last_track(self):
        source = self.path / "competing.mid"
        midi = mido.MidiFile(type=1, ticks_per_beat=360)
        for tempo, count in ((650000, 5), (333333, 3)):
            track = midi.add_track()
            track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=720))
            track.append(mido.MetaMessage("time_signature", numerator=count, denominator=8))
        midi.save(source)
        score = read_score(source)
        self.assertEqual(score.tempos, (Tempo(0, 500000), Tempo(720, 333333)))
        self.assertEqual(score.meters, (Meter(0, 4, 4), Meter(720, 3, 8)))

    def test_excerpt_carries_maps_and_clips_polyphonic_edges(self):
        score = Score(
            480, 1440,
            (Note(0, 0, 60, 70, 900, 80), Note(0, 0, 64, 280, 340, 84), Note(0, 0, 67, 960, 1010, 91)),
            (Tempo(0, 660000), Tempo(250, 720000), Tempo(430, 600000), Tempo(800, 523000)),
            (Meter(0, 5, 8), Meter(280, 7, 8), Meter(350, 3, 8)),
            (Track(0, "Keys", {0: 0}),),
        )
        actual = excerpt(score, 280, 800)
        self.assertEqual(actual, Score(
            480, 520, (Note(0, 0, 60, 0, 520, 80), Note(0, 0, 64, 0, 60, 84)),
            (Tempo(0, 720000), Tempo(150, 600000)),
            (Meter(0, 7, 8), Meter(70, 3, 8)), score.tracks,
        ))
        with self.assertRaisesRegex(ValueError, "positive excerpt"):
            excerpt(score, score.end, score.end + 1)

    def test_rejects_asynchronous_smpte_and_nested_retrigger(self):
        source = self.path / "invalid.mid"
        for smf_type, resolution in ((2, 480), (0, -6200)):
            midi = mido.MidiFile(type=smf_type, ticks_per_beat=resolution)
            midi.add_track()
            midi.save(source)
            with self.assertRaisesRegex(ValueError, "synchronous.*PPQ"):
                read_score(source)
        basic = Score(480, 100, (), (Tempo(0, 500000),), (Meter(0, 4, 4),), (Track(0, "", {}),))
        nested = replace(basic, notes=(Note(0, 0, 60, 0, 100, 81), Note(0, 0, 60, 30, 80, 91)))
        with self.assertRaisesRegex(ValueError, "encoded FIFO"):
            write_score(source, nested)


if __name__ == "__main__":
    unittest.main()
