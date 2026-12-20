"""Offline regression checks for the GNN reader and direct MIDI mapping."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from render import Note, arrange, vlq, write_midi
from joint import compile_pair, marginalize
from run import HERE, load_coupling, load_gnn, posterior_check


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.harmony, self.groove = [
            load_gnn(HERE / "models" / f"{name}.gnn.md")["playback"]
            for name in ("harmony", "groove")
        ]

    def test_groove_and_missing_cues_affect_only_mapped_parts(self):
        score = arrange(self.harmony, self.groove, [0, 0, None], [1, None, 2])
        self.assertEqual(score.tracks["Keys"][2][3], Note(315, 775, 64, 80))
        self.assertEqual(score.tracks["Keys"][2][11], Note(2160, 2620, 64, 72))
        self.assertEqual(len(score.tracks["Keys"][2]), 16)
        drums = score.tracks["Drums"][2]
        self.assertEqual(drums[0], Note(0, 108, 36, 87))
        self.assertEqual(drums[12], Note(3873, 3981, 36, 69))

    def test_standard_midi_header_and_delta(self):
        self.assertEqual(vlq(0x80), b"\x81\x00")
        self.assertEqual(vlq(0x1FFF), b"\xbf\x7f")
        score = arrange(self.harmony, self.groove, [0, 0], [1, 0])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.mid"
            write_midi(path, score)
            data = path.read_bytes()
        self.assertEqual(struct.unpack(">4sIHHH", data[:14]), (b"MThd", 6, 1, 4, 480))
        cursor = 14
        for _ in range(4):
            marker, size = struct.unpack_from(">4sI", data, cursor)
            self.assertEqual(marker, b"MTrk")
            cursor += 8 + size
            self.assertEqual(data[cursor - 3:cursor], b"\xff\x2f\x00")
        self.assertEqual(cursor, len(data))

    def test_gnn_structure_is_enforced(self):
        source = (HERE / "models/harmony.gnn.md").read_text().replace("x>y", "y>x")
        with TemporaryDirectory() as folder:
            model = Path(folder) / "changed.gnn.md"
            model.write_text(source)
            with self.assertRaisesRegex(ValueError, "Unsupported graph"):
                load_gnn(model)

    def test_forward_backward_handles_unobserved_run(self):
        model = {"prior": [0.6, 0.4], "transition": [[0.8, 0.3], [0.2, 0.7]],
                 "emission": [[0.9, 0.05], [0.1, 0.95]], "cues": [None] * 3}
        self.assertLess(posterior_check(model, [[0.6, 0.4]] * 3), 1e-14)


class CoupledTests(unittest.TestCase):
    def test_partial_cue_has_exact_cartesian_likelihood(self):
        harmony = load_gnn(HERE / "models/harmony.gnn.md")["parameters"] | {"cues": [1, None, 3, None]}
        melody = load_gnn(HERE / "models/melody.gnn.md")["parameters"] | {"cues": [None, 2, 4, None]}
        config, _ = load_coupling(HERE / "models/coupling.gnn.md", len(harmony["cues"]))
        pairs, model = compile_pair(config, harmony, melody)
        self.assertEqual(len(pairs), 24)
        self.assertAlmostEqual(sum(model["prior"]), 1)
        for matrix in (model["transition"], model["emission"]):
            for column in zip(*matrix, strict=True):
                self.assertAlmostEqual(sum(column), 1)
        for index, (h, m) in enumerate(pairs):
            expected = [harmony["emission"][0][h], melody["emission"][1][m],
                        harmony["emission"][2][h] * melody["emission"][3][m], 1]
            self.assertEqual([row[index] for row in model["likelihoods"]], expected)
        for axis, part in enumerate((harmony, melody)):
            self.assertAlmostEqual(sum(marginalize(pairs, [model["prior"]], axis, len(part["labels"]))[0]), 1)

    def test_playing_joint_pair_can_differ_from_marginal_modes(self):
        from run import component

        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        sample = [[0.20, 0.35, 0.40, 0.05]]
        result = {"posterior": sample, "filtered": sample, "states": [1], "sampled": [2], "samples": [3]}
        harmony = component(result, 0, pairs, ["one", "two"])
        self.assertEqual(harmony["posterior_played"], [1])
        self.assertGreater(harmony["posterior"][0][0], harmony["posterior"][0][1])


if __name__ == "__main__":
    unittest.main()
