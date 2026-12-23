"""Tests for extended onset context features and long-dwell tie-breaking."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.benchmark import BASELINE
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.extended_exit_cues import FEATURE_NAMES
from coupled_midi.extended_onset_context import (
    build_extended_onset_sample, evaluate_onset_sample, fit_joint_weights,
    load_extended_onset_model, nested_sparse_feature_fit,
    prepare_extended_flat_onset_stage, prepare_long_dwell_context_stage,
)
from coupled_midi.extended_onset_context_benchmark import check_freeze, write_freeze
from coupled_midi.flat_prior import load_flat_onset_model, prepare_flat_contextual_stage
from coupled_midi.flat_prior_benchmark import _load_study_items
from coupled_midi.long_dwell import load_long_dwell_model, onset_probabilities, prepare_long_dwell_stage
from coupled_midi.long_dwell_benchmark import _load_items as load_long_dwell_items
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


def _work_case(work_id="schumann-op48-5", seed=11):
    base = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base, (seed,))
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if work["id"] == work_id:
            return cohort, work, ref_cuts, cue, cases[0][1]
    raise ValueError(work_id)


class ExtendedOnsetContextTests(unittest.TestCase):
    def test_extended_flat_stage_matches_original_when_new_weights_zero(self):
        cohort, work, ref_cuts, cue, case = _work_case("schumann-op48-5")
        flat_spec = load_flat_onset_model()
        old_weights = {"attack": 0.28, "bass": 0.05, "harmonic": 0.11, "phrase": 0.07}
        old_spec = dict(flat_spec)
        for family in FEATURE_FAMILIES:
            old_spec[f"{family}_weight"] = old_weights[family]
        old_stage = prepare_flat_contextual_stage(
            case, cue, old_spec, excerpt_start_tick=work["excerpt"][0],
            active_families=FEATURE_FAMILIES, use_contextual=True,
        )
        weights = {name: 0.0 for name in FEATURE_NAMES}
        weights.update(old_weights)
        new_stage = prepare_extended_flat_onset_stage(
            case, cue, flat_spec, weights, excerpt_start_tick=work["excerpt"][0],
        )
        self.assertEqual(old_stage.packet, new_stage.packet)

    def test_extended_onset_sample_closed_form_matches_oracle(self):
        cohort, work, ref_cuts, cue, case = _work_case("chopin-op28-4")
        flat_spec = load_flat_onset_model()
        sample = build_extended_onset_sample(
            case, cue, flat_spec, ref_cuts, work_id=work["id"], cohort=cohort,
            seed=11, excerpt_start_tick=work["excerpt"][0],
        )
        weights = {name: 0.0 for name in FEATURE_NAMES}
        weights["atk8"] = 0.45
        weights["attack"] = 0.1
        stage = prepare_extended_flat_onset_stage(
            case, cue, flat_spec, weights, excerpt_start_tick=work["excerpt"][0],
        )
        posterior = _oracle(stage.packet)
        from coupled_midi.beyond_eight_bar import onset_distribution
        native = onset_distribution(posterior, entry_state=3, supported_starts=stage.supported_starts)
        from coupled_midi.extended_exit_cues import extended_pair_probs
        closed = extended_pair_probs(sample, weights, 1.5)
        for idx, tick in enumerate(sample["support_ticks"]):
            frame = stage.supported_starts[idx]
            self.assertAlmostEqual(native[frame], closed[idx], places=10)

    def test_nested_selection_is_training_only_and_picks_expected_feature(self):
        # Build real fresh datasets and run nested selection on folds
        base = load_models(BASELINE / "models")
        flat_spec = load_flat_onset_model()
        fresh, hist, _ = _load_study_items(base, (11, 29))
        data = {}
        for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
            wid = work["id"]
            if wid not in ("bach-bwv651", "chopin-op28-4", "schumann-op48-5"):
                continue
            data[wid] = [
                build_extended_onset_sample(
                    case, cue, flat_spec, ref_cuts, work_id=wid, cohort=cohort,
                    seed=seed, excerpt_start_tick=work["excerpt"][0],
                )
                for seed, case in cases
            ]
        fold = nested_sparse_feature_fit(data, l2=1.0, max_log_odds=1.5, nonnegative=True)
        self.assertEqual(fold["selected_feature"], "atk8")
        self.assertGreater(fold["weight_value"], 0.0)
        self.assertLessEqual(fold["weight_value"], 1.5)
        self.assertTrue(all(fold["weights"][n] == 0.0 for n in FEATURE_NAMES if n != "atk8"))
        evals = [evaluate_onset_sample(s, fold["weights"], 1.5) for s in data["schumann-op48-5"]]
        self.assertTrue(all(e["exact"] for e in evals))
        joint = fit_joint_weights(
            [s for wid in data for s in data[wid]], 10, l2=1.0, max_log_odds=1.5, nonnegative=True,
        )
        self.assertTrue(all(v >= 0.0 for v in joint["weights"].values()))
        self.assertEqual(set(joint["weights"]), set(FEATURE_NAMES))

    def test_long_dwell_context_equivalent_to_extended_flat_for_fixed_dwell(self):
        flat_spec = load_flat_onset_model()
        long_spec = load_long_dwell_model()
        cohort, work, ref_cuts, cue, case = _work_case("chopin-op28-4-return")
        weights = {name: 0.0 for name in FEATURE_NAMES}
        weights["atk8"] = 0.5
        flat_stage = prepare_extended_flat_onset_stage(
            case, cue, flat_spec, weights, excerpt_start_tick=work["excerpt"][0],
        )
        long_stage = prepare_long_dwell_context_stage(
            case, cue, long_spec, weights, excerpt_start_tick=work["excerpt"][0],
        )
        flat_probs = onset_probabilities(
            type("S", (), {
                "supported_starts": flat_stage.supported_starts,
                "onset_segment_states": {t: [3] for t in flat_stage.supported_starts},
            })(),
            _oracle(flat_stage.packet),
        )
        long_probs = onset_probabilities(long_stage, _oracle(long_stage.packet))
        self.assertEqual({case.pulse.tick(t): round(p, 10) for t, p in flat_probs.items()},
                         {case.pulse.tick(t): round(p, 10) for t, p in long_probs.items()})

    def test_long_dwell_context_fixes_alias_tie_and_truth_isolation(self):
        _, items = load_long_dwell_items((11,))
        long_spec = load_long_dwell_model()
        # weights as selected by nested protocol (positive atk8); use fitted scale
        weights = {name: 0.0 for name in FEATURE_NAMES}
        weights["atk8"] = 0.55
        for work, score, targets, cue, cases in items:
            seed, case, plan = cases[0]
            stage = prepare_long_dwell_context_stage(
                case, cue, long_spec, weights, excerpt_start_tick=work["excerpt"][0],
            )
            posterior = _oracle(stage.packet)
            probs = onset_probabilities(stage, posterior)
            true_tick = targets["tempo"][0]
            true_frame = next(t for t in stage.supported_starts if case.pulse.tick(t) == true_tick)
            self.assertGreater(probs[true_frame], 0.5)
            poisoned = deepcopy(case)
            for role in ("tempo", "meter"):
                clock = getattr(poisoned, role)
                clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
            stage_p = prepare_long_dwell_context_stage(
                poisoned, cue, long_spec, weights, excerpt_start_tick=work["excerpt"][0],
            )
            self.assertEqual(stage.packet, stage_p.packet)

    def test_truth_poisoning_prior_extended_sample(self):
        cohort, work, ref_cuts, cue, case = _work_case("bach-bwv651")
        flat_spec = load_flat_onset_model()
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        a = build_extended_onset_sample(
            case, cue, flat_spec, ref_cuts, work_id=work["id"], cohort=cohort,
            seed=11, excerpt_start_tick=work["excerpt"][0],
        )
        b = build_extended_onset_sample(
            poisoned, cue, flat_spec, ref_cuts, work_id=work["id"], cohort=cohort,
            seed=11, excerpt_start_tick=work["excerpt"][0],
        )
        self.assertEqual(a, b)

    def test_freeze_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/extended-onset-context-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
