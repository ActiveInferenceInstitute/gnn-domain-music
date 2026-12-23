"""Unit tests for leave-one-work-out learned symbolic weights and exactness."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.benchmark import BASELINE
from coupled_midi.beyond_eight_bar import onset_distribution
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.flat_prior import load_flat_onset_model, prepare_flat_contextual_stage
from coupled_midi.flat_prior_benchmark import DWELL_SETS
from coupled_midi.learned_weights import (
    build_exit_sample, build_onset_sample, conditional_logit_probs, evaluate_exit_sample,
    evaluate_onset_sample, fit_conditional_logit, load_learned_exit_model,
    load_learned_onset_model,
)
from coupled_midi.learned_weights_benchmark import check_freeze, write_freeze
from coupled_midi.calibrated_dwell import load_calibrated_dwell_model, prepare_calibrated_dwell_stage
from coupled_midi.beyond_eight_bar_source import read_beyond_eight_bar_cue
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from real_midi.engine import load_models
from real_midi.study import load_work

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


def _load_work_case(work_id, seed=11):
    b8_dir = REPO / "real_midi/beyond_eight_bar"
    works = json.loads((b8_dir / "provenance.json").read_bytes())["works"]
    work = next(w for w in works if w["id"] == work_id)
    score, targets = load_work(b8_dir, work)
    cue = read_beyond_eight_bar_cue(b8_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
    specs = load_models(BASELINE / "models")
    plan = mask_plan(work, score, targets, seed)
    case, _ = registered_case(work, score, specs, plan, seed)
    return work, case, cue, list(targets["tempo"])


class LearnedWeightTests(unittest.TestCase):
    def test_nonnegative_conditional_logit_planted_weights(self):
        # Synthetic rows: attack supports target, bass/harmonic oppose it; nonnegative must zero those.
        samples = []
        for _ in range(12):
            samples.append({
                "trivial": False,
                "base_log_weights": [0.0, 0.0],
                "features": [[1.0, -1.0, -1.0, 0.0], [-1.0, 1.0, 1.0, 0.0]],
                "target_index": 0,
            })
        nonneg = fit_conditional_logit(samples, l2=0.05, nonnegative=True, kind="onset", max_iter=2000)
        self.assertEqual(set(nonneg["weights"]), set(FEATURE_FAMILIES))
        self.assertTrue(nonneg["converged"])
        self.assertGreater(nonneg["weights"]["attack"], 0.3)
        self.assertEqual(nonneg["weights"]["bass"], 0.0)
        self.assertEqual(nonneg["weights"]["harmonic"], 0.0)
        self.assertEqual(nonneg["weights"]["phrase"], 0.0)

    def test_fit_nonnegative_signed_direction(self):
        samples = []
        for _ in range(9):
            samples.append({
                "trivial": False,
                "base_log_weights": [0.0, 0.0],
                "features": [[1.0, -1.0, -1.0, 0.0], [-1.0, 1.0, 1.0, 0.0]],
                "target_index": 0,
            })
        nonneg = fit_conditional_logit(samples, l2=0.1, nonnegative=True, kind="onset")
        signed = fit_conditional_logit(samples, l2=0.1, nonnegative=False, kind="onset")
        self.assertTrue(nonneg["converged"])
        self.assertTrue(all(v >= 0.0 for v in nonneg["weight_vector"]))
        self.assertGreater(nonneg["weights"]["attack"], 0.0)
        self.assertLess(nonneg["weights"]["bass"], 0.05)
        self.assertTrue(signed["converged"])
        self.assertGreater(signed["weights"]["attack"], 0.0)
        self.assertLess(signed["weights"]["bass"], -0.05)

    def test_conditional_logit_matches_exact_forward_backward(self):
        work, case, cue, ref_cuts = _load_work_case("chopin-op28-4")
        fspec = load_flat_onset_model()
        sample = build_onset_sample(
            case, cue, fspec, ref_cuts, work_id=work["id"], cohort="fresh", seed=11,
            excerpt_start_tick=work["excerpt"][0],
        )
        weights = {"attack": 0.33, "bass": 0.12, "harmonic": 0.21, "phrase": 0.07}
        spec = dict(fspec)
        for family in FEATURE_FAMILIES:
            spec[f"{family}_weight"] = weights[family]
        stage = prepare_flat_contextual_stage(
            case, cue, spec, excerpt_start_tick=work["excerpt"][0], active_families=FEATURE_FAMILIES,
        )
        posterior = _oracle_posterior(stage.packet)
        probs = onset_distribution(posterior, entry_state=3, supported_starts=stage.supported_starts)
        closed = conditional_logit_probs(sample, [weights[f] for f in FEATURE_FAMILIES])
        for idx, t in enumerate(sample["support_ticks"]):
            # Map tick to pulse frame in the stage support.
            frame = stage.supported_starts[idx]
            self.assertAlmostEqual(probs[frame], closed[idx], places=10)
        ev = evaluate_onset_sample(sample, [weights[f] for f in FEATURE_FAMILIES])
        self.assertAlmostEqual(ev["prob_true"], closed[sample["target_index"]], places=12)

    def test_exit_conditional_logit_matches_exact_forward_backward(self):
        work, case, cue, ref_cuts = _load_work_case("bach-bwv651")
        dwell_spec = load_calibrated_dwell_model()
        sample = build_exit_sample(
            case, cue, dwell_spec, DWELL_SETS["bach-bwv651"], ref_cuts,
            work_id=work["id"], cohort="fresh", seed=11,
            excerpt_start_tick=work["excerpt"][0],
        )
        weights = {"attack": 0.27, "bass": 0.0, "harmonic": 0.11, "phrase": 0.04}
        spec = dict(dwell_spec)
        for family in FEATURE_FAMILIES:
            spec[f"exit_{family}_weight"] = weights[family]
        stage = prepare_calibrated_dwell_stage(
            case, cue, spec, DWELL_SETS["bach-bwv651"], excerpt_start_tick=work["excerpt"][0],
            onset_prior_mode="flat", dwell_prior_mode="uniform",
            use_symbolic_exit=True, mode_name="test",
        )
        posterior = _oracle_posterior(stage.packet)
        pairs = sample["pairs"]
        target = pairs[sample["target_index"]]
        branch_idx = stage.candidate_dwells_pulses.index(target["dwell_pulses"])
        frame = next(t for t in stage.supported_starts if case.pulse.tick(t) == target["onset_tick"])
        native_p = posterior[frame][stage.branch_entry_states[branch_idx]]
        closed = evaluate_exit_sample(sample, [weights[f] for f in FEATURE_FAMILIES])
        self.assertAlmostEqual(native_p, closed["prob_true_pair"], places=10)

    def test_truth_poisoning_leaves_learned_samples_identical(self):
        work, case, cue, ref_cuts = _load_work_case("chopin-op28-4")
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        fspec = load_flat_onset_model()
        dwell_spec = load_calibrated_dwell_model()
        a = build_onset_sample(case, cue, fspec, ref_cuts, work_id=work["id"], cohort="fresh", seed=11,
                               excerpt_start_tick=work["excerpt"][0])
        b = build_onset_sample(poisoned, cue, fspec, ref_cuts, work_id=work["id"], cohort="fresh", seed=11,
                               excerpt_start_tick=work["excerpt"][0])
        self.assertEqual(a, b)
        work_r, case_r, cue_r, ref_r = _load_work_case("chopin-op28-4-return")
        case_p = deepcopy(case_r)
        for role in ("tempo", "meter"):
            clock = getattr(case_p, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        ea = build_exit_sample(case_r, cue_r, dwell_spec, DWELL_SETS["chopin-op28-4-return"], ref_r,
                               work_id=work_r["id"], cohort="fresh", seed=11,
                               excerpt_start_tick=work_r["excerpt"][0])
        eb = build_exit_sample(case_p, cue_r, dwell_spec, DWELL_SETS["chopin-op28-4-return"], ref_r,
                               work_id=work_r["id"], cohort="fresh", seed=11,
                               excerpt_start_tick=work_r["excerpt"][0])
        self.assertEqual(ea, eb)

    def test_models_and_freeze_roundtrip(self):
        onset_model = load_learned_onset_model()
        exit_model = load_learned_exit_model()
        self.assertEqual(onset_model["calibration_folds"], "leave_one_work_out")
        self.assertEqual(exit_model["calibration_folds"], "leave_one_work_out")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/learned-weights-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertIn("path", checked)
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
