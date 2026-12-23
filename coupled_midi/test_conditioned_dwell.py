"""Tests for onset-conditioned sparse multi-cut dwell graph and path posterior."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.benchmark import BASELINE
from coupled_midi.conditioned_dwell import (
    load_conditioned_dwell_model, prepare_conditioned_dwell_stage,
    summarize_conditioned_dwell, summarize_path_posterior,
)
from coupled_midi.conditioned_dwell_benchmark import check_freeze, write_freeze
from coupled_midi.flat_prior_benchmark import _load_study_items
from coupled_midi.long_dwell import load_long_dwell_model, onset_probabilities, prepare_long_dwell_stage
from coupled_midi.multi_cut_dwell_benchmark import MULTI_CUT_DWELL_GRID
from real_midi.engine import load_models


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


def _load_multi_cut_cases(seeds=(11, 29, 47)):
    base = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base, seeds)
    out = {}
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if work["id"] in MULTI_CUT_DWELL_GRID:
            out[work["id"]] = (work, score, ref_cuts, cue, cases, steps)
    return out


class ConditionedDwellTests(unittest.TestCase):
    def test_uniform_onset_prior_before_evidence(self):
        spec = load_conditioned_dwell_model()
        for wid, (work, score, ref_cuts, cue, cases, steps) in _load_multi_cut_cases((11,)).items():
            _, case = cases[0]
            stage = prepare_conditioned_dwell_stage(
                case, cue, spec, MULTI_CUT_DWELL_GRID[wid],
                excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
                dwell_prior_mode="uniform", mode_name="test",
            )
            packet = deepcopy(stage.packet)
            packet["likelihoods"] = [[1.0] * stage.state_count for _ in range(case.pulse.size)]
            posterior = _oracle(packet)
            masses = [
                sum(posterior[-1][state] for state in stage.onset_state_sets[t0])
                for t0 in stage.supported_starts
            ]
            expected = 1.0 / len(stage.supported_starts)
            for mass in masses:
                self.assertAlmostEqual(mass, expected, places=10)

    def test_columns_and_path_posterior_match_forward_backward(self):
        spec = load_conditioned_dwell_model()
        for wid, (work, score, ref_cuts, cue, cases, steps) in _load_multi_cut_cases((11, 29)).items():
            for seed, case in cases:
                for onset_mode, dwell_mode in (("flat", "uniform"), ("flat", "metric"), ("geometric", "uniform")):
                    stage = prepare_conditioned_dwell_stage(
                        case, cue, spec, MULTI_CUT_DWELL_GRID[wid],
                        excerpt_start_tick=work["excerpt"][0], onset_prior_mode=onset_mode,
                        dwell_prior_mode=dwell_mode, mode_name="test",
                    )
                    for mat in stage.packet["transitions"]:
                        for col in range(stage.state_count):
                            self.assertAlmostEqual(
                                sum(mat[row][col] for row in range(stage.state_count)), 1.0, places=10
                            )
                    posterior = _oracle(stage.packet)
                    summary = summarize_conditioned_dwell(stage, posterior, ref_cuts)
                    path = summarize_path_posterior(
                        stage, ref_cuts, advance_probability=spec["advance_probability"]
                    )
                    for tick, prob in summary["onset_posterior_by_tick"].items():
                        self.assertAlmostEqual(
                            prob, path["onset_posterior_by_tick"][tick], places=10,
                            msg=f"{wid}/{seed}/{onset_mode}/{dwell_mode}/{tick}",
                        )
                    self.assertAlmostEqual(
                        sum(h["posterior_probability"] for h in path["all_hypotheses"]), 1.0, places=10
                    )

    def test_single_dwell_conditioned_matches_long_dwell_compressed(self):
        cspec = load_conditioned_dwell_model()
        lspec = load_long_dwell_model()
        for wid, (work, score, ref_cuts, cue, cases, steps) in _load_multi_cut_cases((11,)).items():
            _, case = cases[0]
            true_dwells = [float(x) for x in cue.dwell_quarters]
            single = [[dq] for dq in true_dwells]
            cond = prepare_conditioned_dwell_stage(
                case, cue, cspec, single, excerpt_start_tick=work["excerpt"][0],
                onset_prior_mode="flat", dwell_prior_mode="uniform", mode_name="single",
            )
            longst = prepare_long_dwell_stage(
                case, cue, lspec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
            )
            post_c = _oracle(cond.packet)
            post_l = _oracle(longst.packet)
            path = summarize_path_posterior(cond, ref_cuts)
            long_probs = onset_probabilities(longst, post_l)
            long_by_tick = {str(case.pulse.tick(t)): p for t, p in long_probs.items()}
            self.assertEqual(set(path["onset_posterior_by_tick"]), set(long_by_tick))
            for tick in long_by_tick:
                self.assertAlmostEqual(path["onset_posterior_by_tick"][tick], long_by_tick[tick], places=10)
            self.assertEqual(cond.state_count, longst.state_count)

    def test_conditioned_removes_path_dilution_on_negative_works(self):
        spec = load_conditioned_dwell_model()
        cases = _load_multi_cut_cases((11, 29, 47))
        for wid, (work, score, ref_cuts, cue, case_list, steps) in cases.items():
            for seed, case in case_list:
                stage = prepare_conditioned_dwell_stage(
                    case, cue, spec, MULTI_CUT_DWELL_GRID[wid],
                    excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
                    dwell_prior_mode="uniform", mode_name="test",
                )
                posterior = _oracle(stage.packet)
                summary = summarize_conditioned_dwell(stage, posterior, ref_cuts)
                # Conditioned onset posterior must stay near balanced (no 0.12-0.28 path dilution).
                self.assertGreater(summary["prob_true_onset"], 0.45)
                self.assertLess(summary["prob_true_onset"], 0.55)
                self.assertLessEqual(stage.state_count, 64)

    def test_truth_poisoning_isolation(self):
        spec = load_conditioned_dwell_model()
        work, score, ref_cuts, cue, cases, steps = _load_multi_cut_cases((11,))["schumann-op48-5"]
        _, case = cases[0]
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        for onset_mode in ("flat", "geometric"):
            for dwell_mode in ("uniform", "metric"):
                a = prepare_conditioned_dwell_stage(
                    case, cue, spec, MULTI_CUT_DWELL_GRID["schumann-op48-5"],
                    excerpt_start_tick=work["excerpt"][0], onset_prior_mode=onset_mode,
                    dwell_prior_mode=dwell_mode, mode_name="t",
                )
                b = prepare_conditioned_dwell_stage(
                    poisoned, cue, spec, MULTI_CUT_DWELL_GRID["schumann-op48-5"],
                    excerpt_start_tick=work["excerpt"][0], onset_prior_mode=onset_mode,
                    dwell_prior_mode=dwell_mode, mode_name="t",
                )
                self.assertEqual(a.packet, b.packet)

    def test_freeze_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/conditioned-dwell-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
