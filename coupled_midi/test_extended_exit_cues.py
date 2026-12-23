"""Tests for extended multi-scale exit-cue features, weights, and stage."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from coupled_midi.benchmark import BASELINE
from coupled_midi.calibrated_dwell import load_calibrated_dwell_model, prepare_calibrated_dwell_stage
from coupled_midi.contextual_disambiguation import FEATURE_FAMILIES
from coupled_midi.extended_exit_cues import (
    FEATURE_NAMES, build_extended_exit_sample, extended_pair_probs,
    extract_extended_exit_features, fit_generic_conditional_logit,
    load_extended_exit_model, prepare_extended_calibrated_dwell_stage,
)
from coupled_midi.extended_exit_cues_benchmark import check_freeze, write_freeze, _slice_sample
from coupled_midi.flat_prior_benchmark import DWELL_SETS, _load_study_items
from coupled_midi.learned_weights import fit_conditional_logit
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


def _case(work_id="chopin-op28-4-return", seed=11):
    base = load_models(BASELINE / "models")
    fresh, hist, _ = _load_study_items(base, (seed,))
    for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
        if work["id"] == work_id:
            return work, ref_cuts, cue, cases[0][1]
    raise ValueError(work_id)


class ExtendedExitCueTests(unittest.TestCase):
    def test_extended_stage_matches_original_packet_when_new_weights_zero(self):
        work, ref_cuts, cue, case = _case()
        ext_spec = load_extended_exit_model()
        old_spec = load_calibrated_dwell_model()
        weights = [0.31, 0.12, 0.27, 0.08]
        old_full = dict(old_spec)
        ext_full = dict(ext_spec)
        for family, value in zip(FEATURE_FAMILIES, weights, strict=True):
            old_full[f"exit_{family}_weight"] = value
            ext_full[f"exit_{family}_weight"] = value
        for name in FEATURE_NAMES[4:]:
            ext_full[f"exit_{name}_weight"] = 0.0
        old_stage = prepare_calibrated_dwell_stage(
            case, cue, old_full, DWELL_SETS[work["id"]],
            excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
            dwell_prior_mode="uniform", use_symbolic_exit=True, mode_name="old",
        )
        new_stage = prepare_extended_calibrated_dwell_stage(
            case, cue, ext_full, DWELL_SETS[work["id"]],
            excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
            dwell_prior_mode="uniform", use_symbolic_exit=True, mode_name="new",
        )
        self.assertEqual(old_stage.packet, new_stage.packet)

    def test_extended_sample_closed_form_matches_oracle_posterior(self):
        work, ref_cuts, cue, case = _case()
        spec = load_extended_exit_model()
        sample = build_extended_exit_sample(
            case, cue, spec, DWELL_SETS[work["id"]], ref_cuts,
            work_id=work["id"], cohort="fresh", seed=11,
            excerpt_start_tick=work["excerpt"][0], dwell_prior_mode="uniform",
        )
        weights = {name: (0.4 if name in ("pc8", "atk8") else 0.1) for name in FEATURE_NAMES}
        full = dict(spec)
        for name in FEATURE_NAMES:
            full[f"exit_{name}_weight"] = weights[name]
        stage = prepare_extended_calibrated_dwell_stage(
            case, cue, full, DWELL_SETS[work["id"]],
            excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat",
            dwell_prior_mode="uniform", use_symbolic_exit=True, mode_name="test",
        )
        posterior = _oracle(stage.packet)
        target = sample["pairs"][sample["target_index"]]
        branch = stage.candidate_dwells_pulses.index(target["dwell_pulses"])
        frame = next(t for t in stage.supported_starts if case.pulse.tick(t) == target["onset_tick"])
        native_p = posterior[frame][stage.branch_entry_states[branch]]
        closed_p = extended_pair_probs(sample, weights, spec["max_log_odds"])[sample["target_index"]]
        self.assertAlmostEqual(native_p, closed_p, places=10)

    def test_generic_fit_matches_four_feature_fit(self):
        base = load_models(BASELINE / "models")
        fresh, hist, _ = _load_study_items(base, (11,))
        spec = load_extended_exit_model()
        samples = []
        for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist:
            if work["id"] in DWELL_SETS:
                sample = build_extended_exit_sample(
                    case=cases[0][1], cue=cue, dwell_spec=spec,
                    candidate_dwells_quarters=DWELL_SETS[work["id"]], reference_cuts=ref_cuts,
                    work_id=work["id"], cohort=cohort, seed=11,
                    excerpt_start_tick=work["excerpt"][0],
                )
                samples.append(_slice_sample(sample, 4))
        generic = fit_generic_conditional_logit(samples, l2=1.0, nonnegative=True)
        old_format = [{
            "pairs": [
                {"base_log_weight": pair["base_log_weight"], "features": pair["features"][:4]}
                for pair in sample["pairs"]
            ],
            "target_index": sample["target_index"],
        } for sample in samples]
        old = fit_conditional_logit(old_format, l2=1.0, nonnegative=True, kind="exit")
        for name in FEATURE_FAMILIES:
            self.assertAlmostEqual(generic["weights"][name], old["weights"][name], places=8)
        extended = fit_generic_conditional_logit(
            [build_extended_exit_sample(
                case=cases[0][1], cue=cue, dwell_spec=spec,
                candidate_dwells_quarters=DWELL_SETS[work["id"]], reference_cuts=ref_cuts,
                work_id=work["id"], cohort=cohort, seed=11,
                excerpt_start_tick=work["excerpt"][0],
            ) for cohort, work, score, ref_cuts, cue, cases, steps in fresh + hist
              if work["id"] in DWELL_SETS],
            l2=1.0, nonnegative=True,
        )
        self.assertTrue(extended["converged"])
        self.assertTrue(all(v >= 0.0 for v in extended["weight_vector"]))
        self.assertEqual(set(extended["weights"]), set(FEATURE_NAMES))

    def test_truth_poisoning_isolation(self):
        work, ref_cuts, cue, case = _case("bach-bwv651")
        spec = load_extended_exit_model()
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clock = getattr(poisoned, role)
            clock["truth"] = [v if vis else None for v, vis in zip(clock["truth"], clock["visible"], strict=True)]
        a = build_extended_exit_sample(
            case, cue, spec, DWELL_SETS[work["id"]], ref_cuts,
            work_id=work["id"], cohort="fresh", seed=11,
            excerpt_start_tick=work["excerpt"][0],
        )
        b = build_extended_exit_sample(
            poisoned, cue, spec, DWELL_SETS[work["id"]], ref_cuts,
            work_id=work["id"], cohort="fresh", seed=11,
            excerpt_start_tick=work["excerpt"][0],
        )
        self.assertEqual(a, b)
        full = dict(spec)
        for name in FEATURE_NAMES:
            full[f"exit_{name}_weight"] = 0.23
        sa = prepare_extended_calibrated_dwell_stage(
            case, cue, full, DWELL_SETS[work["id"]], excerpt_start_tick=work["excerpt"][0],
            onset_prior_mode="flat", dwell_prior_mode="uniform", use_symbolic_exit=True, mode_name="t",
        )
        sb = prepare_extended_calibrated_dwell_stage(
            poisoned, cue, full, DWELL_SETS[work["id"]], excerpt_start_tick=work["excerpt"][0],
            onset_prior_mode="flat", dwell_prior_mode="uniform", use_symbolic_exit=True, mode_name="t",
        )
        self.assertEqual(sa.packet, sb.packet)

    def test_freeze_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "freeze.json"
            payload = write_freeze(path, (11, 29, 47))
            self.assertEqual(payload["schema"], "gnn-domain-music/extended-exit-cues-protocol-v1")
            checked = check_freeze(path, (11, 29, 47))
            self.assertEqual(len(checked["inputs"]), len(payload["sha256"]))
            with self.assertRaises(ValueError):
                check_freeze(path, (11, 29))


if __name__ == "__main__":
    unittest.main()
