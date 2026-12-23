"""Unit tests for the multi-cut uncertain-dwell state graph (3+ cuts)."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.benchmark import BASELINE
from coupled_midi.flat_prior import inhomogeneous_posterior_check
from coupled_midi.flat_prior_benchmark import _load_study_items
from coupled_midi.multi_cut_dwell import (
    load_multi_cut_model, prepare_multi_cut_dwell_stage, summarize_multi_cut_dwell,
)
from coupled_midi.multi_cut_dwell_benchmark import MULTI_CUT_DWELL_GRID, check_freeze, write_freeze
from real_midi.engine import load_models

REPO = Path(__file__).resolve().parent.parent


def _norm(values):
    total = sum(values)
    return [v / total for v in values]


def _oracle_posterior(packet):
    prior = packet["prior"]
    likes = packet["likelihoods"]
    states = len(prior)
    trans = packet.get("transitions") or [packet["transition"]] * (len(likes) - 1)
    fwd = [_norm([p * e for p, e in zip(prior, likes[0], strict=True)])]
    for t in range(1, len(likes)):
        A, row, prev = trans[t - 1], likes[t], fwd[-1]
        fwd.append(_norm([row[i] * sum(A[i][j] * prev[j] for j in range(states)) for i in range(states)]))
    bwd = [[1.0] * states]
    for t in range(len(likes) - 1, 0, -1):
        A, row, nxt = trans[t - 1], likes[t], bwd[-1]
        bwd.append(_norm([sum(A[i][j] * row[i] * nxt[i] for i in range(states)) for j in range(states)]))
    return [_norm([a * b for a, b in zip(al, be, strict=True)]) for al, be in zip(fwd, reversed(bwd), strict=True)]


def _multi_cut_cases():
    base = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base, (11,))
    out = {}
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if len(ref_cuts) >= 3:
            out[work["id"]] = (work, score, ref_cuts, cue, cases[0][1], steps)
    return out


class MultiCutDwellTests(unittest.TestCase):
    def test_state_graph_shapes_and_column_stochasticity(self):
        spec = load_multi_cut_model()
        cases = _multi_cut_cases()
        self.assertEqual(set(cases), {"chopin-op28-4", "schumann-op48-5"})
        for wid, (work, score, ref_cuts, cue, case, steps) in cases.items():
            grid = MULTI_CUT_DWELL_GRID[wid]
            stage = prepare_multi_cut_dwell_stage(
                case, cue, spec, grid, excerpt_start_tick=work["excerpt"][0],
                onset_prior_mode="flat", dwell_prior_mode="uniform", mode_name="test",
            )
            self.assertEqual(len(stage.stage_branch_entries), len(ref_cuts) - 1)
            # Every transition column sums to one and solves the inhomogeneous audit check.
            for mat in stage.packet["transitions"]:
                for col in range(len(mat)):
                    self.assertAlmostEqual(sum(mat[row][col] for row in range(len(mat))), 1.0, places=11)
            self.assertEqual(len(stage.packet["likelihoods"][0]), len(stage.packet["prior"]))
            posterior = _oracle_posterior(stage.packet)
            err = inhomogeneous_posterior_check(stage.packet, posterior, tolerance=1e-9)
            self.assertLess(err, 1e-9)
            summary = summarize_multi_cut_dwell(stage, posterior, ref_cuts)
            self.assertEqual(len(summary["cut_ticks"]), len(ref_cuts))
            self.assertEqual(len(summary["stage_dwell_posteriors"]), len(ref_cuts) - 1)
            self.assertEqual(len(summary["cut_errors_quarters"]), len(ref_cuts))
            self.assertLess(summary["native_max_error"], 1e-9)
            for dwell_post in summary["stage_dwell_posteriors"]:
                self.assertAlmostEqual(sum(dwell_post.values()), 1.0, places=10)

    def test_chopin_four_cut_stage_includes_true_three_stage_dwell(self):
        spec = load_multi_cut_model()
        work, score, ref_cuts, cue, case, steps = _multi_cut_cases()["chopin-op28-4"]
        stage = prepare_multi_cut_dwell_stage(
            case, cue, spec, MULTI_CUT_DWELL_GRID["chopin-op28-4"],
            excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
            dwell_prior_mode="metric", mode_name="test",
        )
        self.assertEqual(len(stage.packet["transitions"]), case.pulse.size - 1)
        # Three intermediate stages, four ordered cuts; true published dwell 0.5q is a branch in each stage.
        self.assertEqual(len(stage.stage_branch_entries), 3)
        for entries, quarters in zip(stage.stage_branch_entries, stage.stage_candidate_dwells_quarters, strict=True):
            self.assertIn(0.5, quarters)
            self.assertLess(len(entries), len(stage.packet["prior"]))

    def test_truth_poisoning_isolation(self):
        spec = load_multi_cut_model()
        work, score, ref_cuts, cue, case, steps = _multi_cut_cases()["schumann-op48-5"]
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        grid = MULTI_CUT_DWELL_GRID["schumann-op48-5"]
        for onset_mode in ("flat", "geometric"):
            for dwell_mode in ("uniform", "metric"):
                a = prepare_multi_cut_dwell_stage(
                    case, cue, spec, grid, excerpt_start_tick=work["excerpt"][0],
                    onset_prior_mode=onset_mode, dwell_prior_mode=dwell_mode, mode_name="t",
                )
                b = prepare_multi_cut_dwell_stage(
                    poisoned, cue, spec, grid, excerpt_start_tick=work["excerpt"][0],
                    onset_prior_mode=onset_mode, dwell_prior_mode=dwell_mode, mode_name="t",
                )
                self.assertEqual(a.packet, b.packet)

    def test_requires_three_or_more_cuts_and_freeze_roundtrip(self):
        spec = load_multi_cut_model()
        work, score, ref_cuts, cue, case, steps = _multi_cut_cases()["schumann-op48-5"]
        with self.assertRaises(ValueError):
            prepare_multi_cut_dwell_stage(
                case, cue, spec, [[0.5, 1.0]], excerpt_start_tick=work["excerpt"][0]
            )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/multi-cut-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
