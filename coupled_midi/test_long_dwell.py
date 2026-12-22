"""Tests for long-dwell compressed semi-Markov states and proof-bound cues."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.beyond_eight_bar import onset_distribution
from coupled_midi.flat_prior import load_flat_onset_model, prepare_flat_contextual_stage
from coupled_midi.flat_prior_benchmark import _load_study_items
from coupled_midi.benchmark import BASELINE
from coupled_midi.long_dwell import (
    load_long_dwell_model, onset_probabilities, prepare_long_dwell_stage,
)
from coupled_midi.long_dwell_benchmark import (
    CORPUS, _load_items, check_freeze, write_freeze,
)
from coupled_midi.long_dwell_source import read_long_dwell_cue
from real_midi.engine import load_models

REPO = Path(__file__).resolve().parent.parent


def _norm(values):
    total = sum(values)
    return [value / total for value in values]


def _oracle(packet):
    prior = packet["prior"]
    likes = packet["likelihoods"]
    trans = packet.get("transitions") or [packet["transition"]] * (len(likes) - 1)
    states = len(prior)
    fwd = [_norm([p * e for p, e in zip(prior, likes[0], strict=True)])]
    for t in range(1, len(likes)):
        A, row, prev = trans[t - 1], likes[t], fwd[-1]
        fwd.append(_norm([row[i] * sum(A[i][j] * prev[j] for j in range(states)) for i in range(states)]))
    bwd = [[1.0] * states]
    for t in range(len(likes) - 1, 0, -1):
        A, row, nxt = trans[t - 1], likes[t], bwd[-1]
        bwd.append(_norm([sum(A[i][j] * row[i] * nxt[i] for i in range(states)) for j in range(states)]))
    return [_norm([a * b for a, b in zip(al, be, strict=True)]) for al, be in zip(fwd, reversed(bwd), strict=True)]


class LongDwellTests(unittest.TestCase):
    def test_compressed_matches_expanded_flat_posterior_exactly(self):
        base = load_models(BASELINE / "models")
        fspec = load_flat_onset_model()
        lspec = load_long_dwell_model()
        fresh, hist, _ = _load_study_items(base, (11,))
        checked = 0
        for _, work, score, ref_cuts, cue, cases, _ in fresh + hist:
            _, case = cases[0]
            flat = prepare_flat_contextual_stage(
                case, cue, fspec, excerpt_start_tick=work["excerpt"][0], use_contextual=False,
            )
            compressed = prepare_long_dwell_stage(
                case, cue, lspec, excerpt_start_tick=work["excerpt"][0],
            )
            p_flat = onset_distribution(_oracle(flat.packet), entry_state=3, supported_starts=flat.supported_starts)
            p_comp = onset_probabilities(compressed, _oracle(compressed.packet))
            ticks_flat = {case.pulse.tick(t): p for t, p in p_flat.items()}
            ticks_comp = {case.pulse.tick(t): p for t, p in p_comp.items()}
            self.assertEqual(set(ticks_flat), set(ticks_comp))
            for tick in ticks_flat:
                self.assertAlmostEqual(ticks_flat[tick], ticks_comp[tick], places=12)
            self.assertEqual(compressed.state_count, 1 + len(compressed.supported_starts) * (len(cue.rates_bpm) - 1))
            self.assertEqual(compressed.expanded_state_count, 2 * sum(compressed.dwell_pulses) + 4)
            checked += 1
        self.assertEqual(checked, 7)

    def test_long_dwell_enrollment_state_compression(self):
        provenance, items = _load_items((11,))
        self.assertEqual([work["id"] for work, *_ in items], ["grieg-op65-6", "naujalis-op7-popule"])
        lspec = load_long_dwell_model()
        for work, score, targets, cue, cases in items:
            seed, case, plan = cases[0]
            stage = prepare_long_dwell_stage(case, cue, lspec, excerpt_start_tick=work["excerpt"][0])
            self.assertGreater(sum(stage.dwell_pulses), 32)
            self.assertEqual(stage.state_count, 5)
            self.assertEqual(len(stage.supported_starts), 2)
            self.assertGreater(stage.expanded_state_count / stage.state_count, 100)
            for mat in stage.packet["transitions"]:
                for col in range(stage.state_count):
                    self.assertAlmostEqual(sum(mat[row][col] for row in range(stage.state_count)), 1.0, places=11)
            for t0 in stage.supported_starts:
                for j, offset in enumerate(stage.offsets):
                    state = stage.onset_segment_states[t0][j]
                    self.assertTrue(0 < state < stage.state_count)

    def test_proof_bound_cue_rejects_tampering(self):
        record = json.loads((CORPUS / "provenance.json").read_bytes())["works"][0]
        path = CORPUS / record["score_source_file"]
        cue = read_long_dwell_cue(path, record["score_source_sha256"], record["sequence_cue"])
        self.assertEqual(float(cue.dwell_quarters[0]), 164.0)
        self.assertEqual(float(cue.elapsed_quarters), 224.0)
        bad = deepcopy(record["sequence_cue"])
        bad["dwell_quarters"] = [163.0]
        with self.assertRaises(ValueError):
            read_long_dwell_cue(path, record["score_source_sha256"], bad)
        bad2 = deepcopy(record["sequence_cue"])
        bad2["phase_quarters"] = 0.5
        with self.assertRaises(ValueError):
            read_long_dwell_cue(path, record["score_source_sha256"], bad2)
        with self.assertRaises(ValueError):
            read_long_dwell_cue(path, "0" * 64, record["sequence_cue"])

    def test_truth_poisoning_isolation(self):
        _, items = _load_items((11,))
        lspec = load_long_dwell_model()
        work, score, targets, cue, cases = items[0]
        _, case, _ = cases[0]
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        a = prepare_long_dwell_stage(case, cue, lspec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat")
        b = prepare_long_dwell_stage(poisoned, cue, lspec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat")
        self.assertEqual(a.packet, b.packet)
        ga = prepare_long_dwell_stage(case, cue, lspec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="geometric")
        gb = prepare_long_dwell_stage(poisoned, cue, lspec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="geometric")
        self.assertEqual(ga.packet, gb.packet)

    def test_freeze_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/long-dwell-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
