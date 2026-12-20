"""Unit tests for all six beyond-eight-bar experiments and UI boundary features."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from coupled_midi.beyond_eight_bar import (
    load_boundary_model, prepare_boundary_stage,
)
from coupled_midi.beyond_eight_bar_source import read_beyond_eight_bar_cue
from coupled_midi.contextual_disambiguation import (
    ablation_configs, load_contextual_model, load_sixteen_bar_model,
    prepare_contextual_stage,
)
from coupled_midi.matrix_dashboard import write_dashboard
from coupled_midi.phase_evidence_dashboard import add_evidence_panel
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from coupled_midi.uncertain_alignment import (
    inject_meter_change, load_soft_alignment_model, prepare_soft_alignment_stage,
)
from coupled_midi.uncertain_dwell import (
    load_uncertain_dwell_model, prepare_uncertain_dwell_stage,
)
from real_midi.engine import load_models
from real_midi.study import load_work, sha

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "real_midi/beyond_eight_bar"


def _load_fixture(work_id, seed=11):
    prov = json.loads((CORPUS / "provenance.json").read_bytes())
    work = next(w for w in prov["works"] if w["id"] == work_id)
    score, targets = load_work(CORPUS, work)
    cue = read_beyond_eight_bar_cue(
        CORPUS / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"]
    )
    base_specs = load_models(REPO / "real_midi/models")
    plan = mask_plan(work, score, targets, seed)
    case, _ = registered_case(work, score, base_specs, plan, seed)
    return work, score, targets, cue, case


class BeyondEightBarTests(unittest.TestCase):
    def test_all_three_source_proofs_and_rejection(self):
        prov = json.loads((CORPUS / "provenance.json").read_bytes())
        for work in prov["works"]:
            cue = read_beyond_eight_bar_cue(
                CORPUS / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"]
            )
            self.assertEqual(int(cue.elapsed_quarters * work["ppq"]), work["change_ticks"]["tempo"][0])
        # Reject wrong SHA
        w0 = prov["works"][0]
        with self.assertRaises(ValueError):
            read_beyond_eight_bar_cue(CORPUS / w0["score_source_file"], "0" * 64, w0["sequence_cue"])
        # Reject mismatched meter
        bad = deepcopy(w0["sequence_cue"])
        bad["bar_meter"] = [3, 4]
        with self.assertRaises(ValueError):
            read_beyond_eight_bar_cue(CORPUS / w0["score_source_file"], w0["score_source_sha256"], bad)

    def test_all_five_gnn_specs_load(self):
        self.assertEqual(load_boundary_model()["abstention_min_support"], 2)
        self.assertEqual(load_sixteen_bar_model()["sixteen_bar_period_bars"], 16)
        self.assertEqual(load_contextual_model()["window_pulses"], 4)
        self.assertEqual(load_soft_alignment_model()["sigma_pulses"], 1.0)
        self.assertEqual(load_uncertain_dwell_model()["max_branch_count"], 6)

    def test_exp1_surviving_alias_and_negative_controls(self):
        work, _, _, cue, case = _load_fixture("bach-bwv651")
        spec = load_boundary_model()
        ex0 = work["excerpt"][0]
        s4 = prepare_boundary_stage(case, cue, spec, "four_bar", excerpt_start_tick=ex0)
        s8 = prepare_boundary_stage(case, cue, spec, "eight_bar", excerpt_start_tick=ex0)
        s_nc = prepare_boundary_stage(case, cue, spec, "no_cue", excerpt_start_tick=ex0)
        s_mm = prepare_boundary_stage(case, cue, spec, "mismatched_meter", excerpt_start_tick=ex0, override_meter=(3, 4))
        self.assertEqual(len(s4.supported_starts), 3)
        self.assertEqual(len(s8.supported_starts), 2)
        self.assertTrue(s8.applied)
        self.assertEqual(s_nc.packet, s4.packet)
        self.assertEqual(s_mm.packet, s4.packet)
        self.assertEqual(s_mm.fallback_reason, "mismatched_meter_witness")
        self.assertTrue(any("Zeroed by eight-bar" in r for r in s8.entry_rules))

    def test_exp2_contextual_truth_poisoning_isolation(self):
        work, _, _, cue, case = _load_fixture("chopin-op28-4")
        bspec = load_boundary_model()
        cspec = load_contextual_model()
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clk = getattr(poisoned, role)
            clk["truth"] = [v if vis else None for v, vis in zip(clk["truth"], clk["visible"], strict=True)]
        a, da = prepare_contextual_stage(case, cue, bspec, cspec, excerpt_start_tick=work["excerpt"][0])
        b, db = prepare_contextual_stage(poisoned, cue, bspec, cspec, excerpt_start_tick=work["excerpt"][0])
        self.assertEqual(a.packet, b.packet)
        self.assertEqual(da["raw_features_by_tick"], db["raw_features_by_tick"])
        self.assertEqual(len(ablation_configs()), 9)

    def test_exp3_soft_alignment_and_meter_change_fallback(self):
        work, _, _, cue, case = _load_fixture("bach-bwv847")
        bspec = load_boundary_model()
        sspec = load_soft_alignment_model()
        ex0 = work["excerpt"][0]
        # Under +1 pulse shift, soft keeps all candidates alive with positive kernel weights
        soft = prepare_soft_alignment_stage(case, cue, bspec, sspec, excerpt_start_tick=ex0, origin_shift_pulses=1, mode="soft")
        self.assertEqual(len(soft.supported_starts), len(soft.candidate_starts))
        self.assertTrue(all(soft.packet["likelihoods"][t][3] > 0 for t in soft.candidate_starts))
        # Under injected midpoint meter change, explicit uniform fallback triggers
        mc = inject_meter_change(case, (2, 4))
        fb = prepare_soft_alignment_stage(mc, cue, bspec, sspec, excerpt_start_tick=ex0, mode="soft")
        self.assertFalse(fb.meter_witnessed)
        self.assertEqual(fb.fallback_reason, "meter_change_or_mismatch_uniform_fallback")
        self.assertEqual(len(fb.supported_starts), len(fb.candidate_starts))

    def test_exp5_uncertain_dwell_column_stochastic(self):
        work, _, _, cue, case = _load_fixture("chopin-op28-4-return")
        spec = load_uncertain_dwell_model()
        st = prepare_uncertain_dwell_stage(
            case, cue, spec, [1.0, 1.5, 2.0, 2.5, 3.0], excerpt_start_tick=work["excerpt"][0]
        )
        A = st.packet["transition"]
        n = len(A)
        for j in range(n):
            self.assertAlmostEqual(sum(A[i][j] for i in range(n)), 1.0, places=12)
        self.assertEqual(len(st.branch_entry_states), 5)

    def test_exp6_dashboard_favicon_and_boundary_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = {
                "ticks": [0, 192, 384, 576],
                "transition": [[1, 0], [0, 1]],
                "emission": [[[1.0, 1.0], [0.0, 0.0]]] * 4,
                "posterior": [[[0.5], [0.5]]] * 4,
                "rate_labels": ["Initial"],
                "state_labels": ["Initial · steady", "Initial · change"],
                "regimes": ["steady", "change"],
                "score_rate_order": [42, 36, 42],
                "entry_rule_by_pulse": ["r0", "r1", "r2", "r3"],
                "abstention_summary": {"abstained": True, "surviving_mode_count": 2, "top_mode_mass": 0.6, "onset_entropy_bits": 0.97},
                "dwell_posterior": {"1": 0.2, "2": 0.8},
            }
            (root / "trace.json").write_text(json.dumps({"trial": {"work": "w", "seed": 11, "eight_bar": {"cut_ticks": []}, "uncertain_dwell": {"cut_ticks": []}, "metrics": {"eight_bar": {"tempo": {"target_changes": []}}, "uncertain_dwell": {"tempo": {"target_changes": []}}}}}))
            (root / "m8.json").write_text(json.dumps(trace))
            (root / "mu.json").write_text(json.dumps(trace))
            entry = {
                "title": "Test", "attribution": "CC0-1.0", "ppq": 384,
                "variants": {
                    "original": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6]},
                    "observed": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6]},
                    "coupled": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6]},
                    "capped": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6]},
                    "gate": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6]},
                    "eight_bar": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6], "duration_seconds": 0.8},
                    "uncertain_dwell": {"audio": "a.wav", "midi": "a.mid", "pulse_seconds": [0.0, 0.2, 0.4, 0.6], "duration_seconds": 0.8},
                },
                "matrix_trace": "m8.json",
                "matrix_variants": {"eight_bar": "m8.json", "uncertain_dwell": "mu.json"},
            }
            dash = root / "dashboard.html"
            write_dashboard(dash, [entry])
            add_evidence_panel(dash, [entry], [("Test", {"trials": []})])
            html = dash.read_text(encoding="utf-8")
            self.assertIn('<link rel="icon" href="data:,">', html)
            self.assertIn("ev-boundary-scales", html)
            self.assertIn("ev-dwell-chart", html)
            self.assertIn("entry_rule_by_pulse", html)


if __name__ == "__main__":
    unittest.main()
