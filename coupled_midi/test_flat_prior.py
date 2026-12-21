"""Unit tests for flat onset priors, inhomogeneous FB oracle, Schumann Op. 48/5, and calibrated dwell."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from coupled_midi.calibrated_dwell import load_calibrated_dwell_model, prepare_calibrated_dwell_stage
from coupled_midi.contextual_disambiguation import ablation_configs
from coupled_midi.flat_prior import (
    _build_flat_transitions, inhomogeneous_posterior_check,
    load_flat_onset_model, load_flat_soft_model,
    prepare_flat_contextual_stage, prepare_flat_soft_alignment_stage,
)
from coupled_midi.flat_prior_source import read_flat_prior_cue
from coupled_midi.beyond_eight_bar_source import read_beyond_eight_bar_cue
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from coupled_midi.uncertain_alignment import inject_meter_change
from real_midi.engine import load_models
from real_midi.study import load_work

REPO = Path(__file__).resolve().parent.parent


def _norm(v):
    s = sum(v)
    return [x / s for x in v]


def _oracle_posterior(packet):
    """Exact forward-backward posterior for testing flat onset uniformity."""
    prior = packet["prior"]
    likes = packet["likelihoods"]
    trans = packet["transitions"]
    n, m = len(likes), len(prior)
    fwd = [_norm([p * e for p, e in zip(prior, likes[0], strict=True)])]
    for t in range(1, n):
        A, r, prev = trans[t - 1], likes[t], fwd[-1]
        fwd.append(_norm([r[i] * sum(A[i][j] * prev[j] for j in range(m)) for i in range(m)]))
    bwd = [[1.0] * m]
    for t in range(n - 1, 0, -1):
        A, r, nxt = trans[t - 1], likes[t], bwd[-1]
        bwd.append(_norm([sum(A[i][j] * r[i] * nxt[i] for i in range(m)) for j in range(m)]))
    return [_norm([a * b for a, b in zip(al, be, strict=True)]) for al, be in zip(fwd, reversed(bwd), strict=True)]


class FlatPriorTests(unittest.TestCase):
    def test_schumann_op48_5_proof_and_rejections(self):
        fp_dir = REPO / "real_midi/flat_prior_challenge"
        work = json.loads((fp_dir / "provenance.json").read_bytes())["works"][0]
        cue = read_flat_prior_cue(fp_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
        self.assertEqual(int(cue.elapsed_quarters * work["ppq"]), 15264)
        self.assertEqual(float(cue.pickup_quarters), 0.25)
        with self.assertRaises(ValueError):
            read_flat_prior_cue(fp_dir / work["score_source_file"], "0" * 64, work["sequence_cue"])
        bad = deepcopy(work["sequence_cue"])
        bad["pickup_quarters"] = 0.5
        with self.assertRaises(ValueError):
            read_flat_prior_cue(fp_dir / work["score_source_file"], work["score_source_sha256"], bad)

    def test_telescoping_flat_prior_exact_uniformity(self):
        for support in ([5, 69], [5, 37, 69], [5, 21, 37, 69]):
            n = 75
            size, final, cuts = 6, 4, [2, 4]
            trans = _build_flat_transitions(n, size, final, cuts, support)
            likes = [[1.0] * size for _ in range(n)]
            packet = {"prior": [1.0] + [0.0] * (size - 1), "transitions": trans, "likelihoods": likes}
            post = _oracle_posterior(packet)
            err = inhomogeneous_posterior_check(packet, post, tolerance=1e-12)
            self.assertLess(err, 1e-12)
            masses = [post[t][3] for t in support]
            expected = 1.0 / len(support)
            for m in masses:
                self.assertAlmostEqual(m, expected, places=12)

    def test_truth_poisoning_isolation_contextual_and_exit_dwell(self):
        b8_dir = REPO / "real_midi/beyond_eight_bar"
        work = next(w for w in json.loads((b8_dir / "provenance.json").read_bytes())["works"] if w["id"] == "chopin-op28-4")
        sc, tgt = load_work(b8_dir, work)
        cue = read_beyond_eight_bar_cue(b8_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
        base = load_models(REPO / "real_midi/models")
        case, _ = registered_case(work, sc, base, mask_plan(work, sc, tgt, 11), 11)
        poisoned = deepcopy(case)
        for role in ("tempo", "meter"):
            clk = getattr(poisoned, role)
            clk["truth"] = [v if vis else None for v, vis in zip(clk["truth"], clk["visible"], strict=True)]
        fspec = load_flat_onset_model()
        for _, fams in ablation_configs():
            a = prepare_flat_contextual_stage(case, cue, fspec, excerpt_start_tick=work["excerpt"][0], active_families=fams)
            b = prepare_flat_contextual_stage(poisoned, cue, fspec, excerpt_start_tick=work["excerpt"][0], active_families=fams)
            self.assertEqual(a.packet, b.packet)
        # Also verify calibrated dwell with symbolic exit cues
        w_ret = next(w for w in json.loads((b8_dir / "provenance.json").read_bytes())["works"] if w["id"] == "chopin-op28-4-return")
        sc_r, tgt_r = load_work(b8_dir, w_ret)
        cue_r = read_beyond_eight_bar_cue(b8_dir / w_ret["score_source_file"], w_ret["score_source_sha256"], w_ret["sequence_cue"])
        case_r, _ = registered_case(w_ret, sc_r, base, mask_plan(w_ret, sc_r, tgt_r, 11), 11)
        p_r = deepcopy(case_r)
        for role in ("tempo", "meter"):
            clk = getattr(p_r, role)
            clk["truth"] = [v if vis else None for v, vis in zip(clk["truth"], clk["visible"], strict=True)]
        cd_spec = load_calibrated_dwell_model()
        for op_m, dp_m, use_ex in (("flat", "uniform", True), ("flat", "metric", True)):
            sa = prepare_calibrated_dwell_stage(case_r, cue_r, cd_spec, [1.0, 1.5, 2.0, 2.5, 3.0], excerpt_start_tick=w_ret["excerpt"][0], onset_prior_mode=op_m, dwell_prior_mode=dp_m, use_symbolic_exit=use_ex, mode_name="t")
            sb = prepare_calibrated_dwell_stage(p_r, cue_r, cd_spec, [1.0, 1.5, 2.0, 2.5, 3.0], excerpt_start_tick=w_ret["excerpt"][0], onset_prior_mode=op_m, dwell_prior_mode=dp_m, use_symbolic_exit=use_ex, mode_name="t")
            self.assertEqual(sa.packet, sb.packet)

    def test_flat_soft_alignment_and_meter_fallback(self):
        b8_dir = REPO / "real_midi/beyond_eight_bar"
        work = next(w for w in json.loads((b8_dir / "provenance.json").read_bytes())["works"] if w["id"] == "bach-bwv847")
        sc, tgt = load_work(b8_dir, work)
        cue = read_beyond_eight_bar_cue(b8_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
        base = load_models(REPO / "real_midi/models")
        case, _ = registered_case(work, sc, base, mask_plan(work, sc, tgt, 11), 11)
        fsoft = load_flat_soft_model()
        st = prepare_flat_soft_alignment_stage(case, cue, fsoft, excerpt_start_tick=work["excerpt"][0], origin_shift_pulses=0)
        self.assertIsNone(st.fallback_reason)
        mc = inject_meter_change(case, (2, 4))
        st_fb = prepare_flat_soft_alignment_stage(mc, cue, fsoft, excerpt_start_tick=work["excerpt"][0])
        self.assertEqual(st_fb.fallback_reason, "meter_change_or_mismatch_uniform_fallback")


if __name__ == "__main__":
    unittest.main()
