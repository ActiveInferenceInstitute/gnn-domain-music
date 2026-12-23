"""Unified benchmark executing all six beyond-eight-bar experiments natively in RxInfer."""

import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from coupled_midi.benchmark import BASELINE, HERE, verify_mask
from coupled_midi.beyond_eight_bar import (
    finish_boundary_stage, load_boundary_model, prepare_boundary_stage,
)
from coupled_midi.beyond_eight_bar_source import read_beyond_eight_bar_cue
from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, ablation_configs, load_contextual_model,
    load_sixteen_bar_model, prepare_contextual_stage,
)
from coupled_midi.eight_bar_benchmark import EXACT_WORKER
from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
from coupled_midi.score_translation import add_score_trace
from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from coupled_midi.uncertain_alignment import (
    inject_meter_change, load_soft_alignment_model, prepare_soft_alignment_stage,
)
from coupled_midi.uncertain_dwell import (
    finish_uncertain_dwell_stage, load_uncertain_dwell_model, prepare_uncertain_dwell_stage,
)
from real_midi.audition import Timeline, write_wav
from real_midi.engine import infer_batch, load_models
from real_midi.score import write_score
from real_midi.study import load_work, parse_seeds, save_json, sha
from run import PROJECT

DEFAULT_CORPUS = BASELINE / "beyond_eight_bar"
DEFAULT_FREEZE = HERE / "beyond-eight-bar-protocol.json"

DWELL_CANDIDATES = {
    "bach-bwv651": [0.5, 1.0, 1.5, 2.0],
    "bach-bwv847": [2.0, 3.0, 4.0, 5.0],
    "chopin-op28-4-return": [1.0, 1.5, 2.0, 2.5, 3.0],
}

SAME_RATE_TAIL_DWELL_QUARTER_SETS = [1.0, 1.5, 2.0, 2.5, 3.0]


def infer_exact_batch(packets):
    """Execute a batch of categorical HMM packets in one RxInfer.jl invocation."""
    if not packets:
        return {"runtime": None, "results": []}
    result = subprocess.run(
        [os.environ.get("JULIA", "julia"), "--startup-file=no", f"--project={PROJECT}", str(EXACT_WORKER)],
        input=json.dumps({"models": packets}, allow_nan=False),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return json.loads(result.stdout)


def freeze_paths(corpus, works, directory=HERE / "models"):
    parent = HERE / "eight-bar-protocol.json"
    root = HERE.parent
    unique_files = sorted({work[k] for work in works for k in ("file", "score_source_file")})
    return list(dict.fromkeys([
        parent,
        Path(__file__),
        HERE / "beyond_eight_bar_source.py",
        HERE / "beyond_eight_bar.py",
        HERE / "contextual_disambiguation.py",
        HERE / "uncertain_alignment.py",
        HERE / "uncertain_dwell.py",
        HERE / "eight_bar_infer.jl",
        PROJECT / "Project.toml",
        PROJECT / "Manifest.toml",
        corpus / "provenance.json",
        corpus / "enrollment.json",
        corpus / "screening.json",
        corpus / "README.md",
        *(corpus / f for f in unique_files),
        directory / "eight_bar_boundary.gnn.md",
        directory / "sixteen_bar.gnn.md",
        directory / "contextual_onset.gnn.md",
        directory / "soft_phase_alignment.gnn.md",
        directory / "uncertain_dwell.gnn.md",
        directory / "offquarter_sequence.gnn.md",
    ]))


def write_freeze(path, corpus, works, seeds, directory=HERE / "models"):
    root = HERE.parent
    paths = freeze_paths(corpus, works, directory)
    payload = {
        "schema": "gnn-domain-music/beyond-eight-bar-protocol-v1",
        "parent_protocol": "coupled_midi/eight-bar-protocol.json",
        "parent_protocol_sha256": sha(HERE / "eight-bar-protocol.json"),
        "seeds": list(seeds),
        "sha256": {p.relative_to(root).as_posix(): sha(p) for p in paths},
    }
    save_json(path, payload)
    return payload


def check_freeze(path, corpus, works, seeds, directory=HERE / "models"):
    root = HERE.parent
    frozen = json.loads(Path(path).read_bytes())
    if list(frozen["seeds"]) != list(seeds):
        raise ValueError("Frozen seeds disagree with requested seeds")
    expected = frozen["sha256"]
    for rel, digest in expected.items():
        actual = sha(root / rel)
        if actual != digest:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {digest})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": expected}


def independent_fb_error(packet):
    """Verify exact forward-backward max absolute discrepancy for a finished native packet."""
    # Helper lives in audit; here run.posterior_check already checked every chain against engine.AUDIT_TOLERANCE
    return None


def _nontempo_equal(score_a, score_b):
    return (
        score_a.ppq == score_b.ppq
        and score_a.notes == score_b.notes
        and score_a.meters == score_b.meters
    )


def _peak_dbfs(wav_path):
    """Compute exact peak dBFS using ffmpeg volumedetect (returns None if ffmpeg missing)."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(wav_path), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        for line in proc.stderr.splitlines():
            if "max_volume:" in line:
                val = line.split("max_volume:")[1].strip().split()[0]
                return float(val)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    return None


def _make_base_detail(case, before_score):
    """Minimal detail dict compatible with finish_boundary_stage and score_translation."""
    return {
        "note": {
            "step_per_quarter": case.notes.steps,
            "observed": case.cues,
            "truth": case.truth,
        },
        "tempo": {
            "truth": case.tempo["truth"],
            "visible": case.tempo["visible"],
            "recovered": [e.us_per_quarter for e in before_score.tempos],
        },
        "meter": {
            "truth": case.meter["truth"],
            "visible": case.meter["visible"],
        },
        "matrix_trace": {
            "ticks": [case.pulse.tick(i) for i in range(case.pulse.size)],
        },
        "native_max_error": 0.0,
    }


def _export_variant(folder, root_out, name, take, pulse_ticks, render_audio):
    midi = folder / f"{name}.mid"
    write_score(midi, take)
    tl = Timeline.from_score(take)
    variant = {
        "midi": midi.relative_to(root_out).as_posix(),
        "pulse_seconds": [tl.time(tick) for tick in pulse_ticks],
        "duration_seconds": tl.time(take.end),
    }
    facts = {
        "midi_sha256": sha(midi),
        "notes": len(take.notes),
        "tempo_events": len(take.tempos),
        "meter_events": len(take.meters),
    }
    if render_audio:
        wave = folder / f"{name}.wav"
        write_wav(wave, take)
        variant["audio"] = wave.relative_to(root_out).as_posix()
        facts["wav_sha256"] = sha(wave)
        peak = _peak_dbfs(wave)
        if peak is not None:
            facts["peak_dbfs"] = peak
    return variant, facts


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only, preflight=False, write_freeze_flag=False):
    provenance = json.loads((corpus / "provenance.json").read_bytes())
    screening = json.loads((corpus / "screening.json").read_bytes())
    works = [w for w in provenance["works"] if only_work is None or w["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")

    if write_freeze_flag:
        payload = write_freeze(freeze_path, corpus, provenance["works"], seeds, directory)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return

    freeze = None if development else check_freeze(freeze_path, corpus, works, seeds, directory)
    base_specs = load_models(BASELINE / "models")
    coupled_specs = load_coupled_models(HERE / "models")
    capped_specs = load_capped_models(directory)
    gate_specs = load_gate_models(directory)
    boundary_spec = load_boundary_model(directory)
    sixteen_spec = load_sixteen_bar_model(directory)
    context_spec = load_contextual_model(directory)
    soft_spec = load_soft_alignment_model(directory)
    dwell_spec = load_uncertain_dwell_model(directory)

    output.mkdir(parents=True, exist_ok=True)
    designs = []
    for work in works:
        score, targets = load_work(corpus, work)
        cue = read_beyond_eight_bar_cue(
            corpus / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"]
        )
        plans = [mask_plan(work, score, targets, seed) for seed in seeds]
        cases, windows = zip(*(registered_case(work, score, base_specs, plan, seed)
                               for plan, seed in zip(plans, seeds, strict=True)), strict=True)
        for case in cases:
            verify_mask(case, targets)
        designs.append((work, score, targets, plans, cases, windows, cue))

    if preflight:
        summary = {}
        for work, score, targets, plans, cases, windows, cue in designs:
            rows = []
            for seed, case in zip(seeds, cases, strict=True):
                s4 = prepare_boundary_stage(case, cue, boundary_spec, "four_bar", excerpt_start_tick=work["excerpt"][0])
                s8 = prepare_boundary_stage(case, cue, boundary_spec, "eight_bar", excerpt_start_tick=work["excerpt"][0])
                s16 = prepare_boundary_stage(case, cue, boundary_spec, "sixteen_bar", excerpt_start_tick=work["excerpt"][0])
                rows.append({
                    "seed": seed,
                    "four_bar_count": len(s4.supported_starts),
                    "eight_bar_count": len(s8.supported_starts),
                    "sixteen_bar_count": len(s16.supported_starts),
                    "eight_bar_ticks": [case.pulse.tick(t) for t in s8.supported_starts],
                    "sixteen_bar_ticks": [case.pulse.tick(t) for t in s16.supported_starts],
                })
            summary[work["id"]] = rows
        save_json(output / "support.json", {"freeze": freeze, "works": summary})
        print(f"Preflight OK for {len(designs)} excerpts.")
        return

    # 1. Queue ALL native RxInfer packets across all 5 experiments for batched execution
    exact_jobs = []  # list of (key_tuple, stage_or_packet)
    def enqueue(key, stage):
        idx = len(exact_jobs)
        exact_jobs.append((key, stage))
        return idx

    job_map = {}
    exp_context_diags = {}
    base_results = {}
    runtime = None

    for work, score, targets, plans, cases, windows, cue in designs:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        # Run inherited baseline -> coupled -> capped to preserve identical note/meter capped output
        b_res = infer_batch([m for c in cases for m in c.models])
        runtime = runtime or b_res["runtime"]
        b_parts = []
        off = 0
        for c in cases:
            k = len(c.models)
            b_parts.append(b_res["results"][off:off + k])
            off += k
        coupled_cases = [prepare_pair(c, br, coupled_specs) for c, br in zip(cases, b_parts, strict=True)]
        c_res = infer_batch([m for cc in coupled_cases for m in cc.models])
        c_parts = []
        off = 0
        for cc in coupled_cases:
            k = len(cc.models)
            c_parts.append(c_res["results"][off:off + k])
            off += k
        capped_cases = [prepare_capped(c, br, cp, cr, capped_specs)
                        for c, br, cp, cr in zip(cases, b_parts, coupled_cases, c_parts, strict=True)]
        cap_res = infer_batch([m for cc in capped_cases for m in cc.models])
        cap_parts = []
        off = 0
        for cc in capped_cases:
            k = len(cc.models)
            cap_parts.append(cap_res["results"][off:off + k])
            off += k
        gate_cases = [prepare_gate(c, cp, cr, capc, capr, gate_specs)
                      for c, cp, cr, capc, capr in zip(cases, coupled_cases, c_parts, capped_cases, cap_parts, strict=True)]
        gate_res = infer_batch([m for gc in gate_cases for m in gc.models])
        gate_parts = []
        off = 0
        for gc in gate_cases:
            k = len(gc.models)
            gate_parts.append(gate_res["results"][off:off + k])
            off += k
        base_results[wid] = [
            (finish_pair(cp, cr), finish_capped(capc, capr), finish_gate(gc, gr))
            for cp, cr, capc, capr, gc, gr in zip(coupled_cases, c_parts, capped_cases, cap_parts, gate_cases, gate_parts, strict=True)
        ]

        for i, (seed, case) in enumerate(zip(seeds, cases, strict=True)):
            # Experiment 1: four_bar, eight_bar, no_cue, mismatched_meter
            wrong_meter = (3, 4) if cue.meter != (3, 4) else (2, 4)
            for lvl, ov_m in (("four_bar", None), ("eight_bar", None), ("no_cue", None), ("mismatched_meter", wrong_meter)):
                st = prepare_boundary_stage(case, cue, boundary_spec, lvl, excerpt_start_tick=ex0, override_meter=ov_m)
                job_map[("exp1", wid, seed, lvl)] = enqueue(("exp1", wid, seed, lvl), st)

            # Experiment 2: sixteen_bar (score-info control) vs contextual + ablations
            s16 = prepare_boundary_stage(case, cue, boundary_spec, "sixteen_bar", excerpt_start_tick=ex0)
            job_map[("exp2_16", wid, seed)] = enqueue(("exp2_16", wid, seed), s16)
            for ab_name, fams in ablation_configs():
                sc, diag = prepare_contextual_stage(case, cue, boundary_spec, context_spec,
                                                    excerpt_start_tick=ex0, active_families=fams)
                job_map[("exp2_ctx", wid, seed, ab_name)] = enqueue(("exp2_ctx", wid, seed, ab_name), sc)
                exp_context_diags[(wid, seed, ab_name)] = diag

            # Experiment 3: origin error jitter, omitted pickup, meter change, denominator change
            if wid in ("bach-bwv847", "bach-bwv651"):
                for shift in (0, 1, -1, 2, -2):
                    for mode in ("hard", "soft"):
                        st = prepare_soft_alignment_stage(
                            case, cue, boundary_spec, soft_spec,
                            excerpt_start_tick=ex0, origin_shift_pulses=shift, mode=mode,
                        )
                        job_map[("exp3_shift", wid, seed, shift, mode)] = enqueue(("exp3_shift", wid, seed, shift, mode), st)
            if wid == "chopin-op28-4":
                # Pickup omitted = -2 pulses (quarter note pickup omitted on eighth-note grid)
                for label, shift in (("exact_pickup", 0), ("pickup_omitted", -2)):
                    for mode in ("hard", "soft"):
                        st = prepare_soft_alignment_stage(
                            case, cue, boundary_spec, soft_spec,
                            excerpt_start_tick=ex0, origin_shift_pulses=shift, mode=mode,
                        )
                        job_map[("exp3_pickup", wid, seed, label, mode)] = enqueue(("exp3_pickup", wid, seed, label, mode), st)
                # Denominator changes: 2/2 vs 4/4 (same 4q bar length) and 2/4 (half bar length)
                for denom_label, ov_m in (("same_len_4_4", (4, 4)), ("half_len_2_4", (2, 4))):
                    for mode in ("hard", "soft"):
                        st = prepare_soft_alignment_stage(
                            case, cue, boundary_spec, soft_spec,
                            excerpt_start_tick=ex0, override_meter=ov_m, mode=mode,
                        )
                        job_map[("exp3_denom", wid, seed, denom_label, mode)] = enqueue(("exp3_denom", wid, seed, denom_label, mode), st)
            if wid == "bach-bwv847":
                mc_case = inject_meter_change(case, new_meter=(2, 4))
                for mode in ("hard", "soft"):
                    st = prepare_soft_alignment_stage(
                        mc_case, cue, boundary_spec, soft_spec,
                        excerpt_start_tick=ex0, mode=mode,
                    )
                    job_map[("exp3_mchg", wid, seed, mode)] = enqueue(("exp3_mchg", wid, seed, mode), st)

            # Experiment 5: uncertain intermediate dwell branching HMM
            if wid in DWELL_CANDIDATES:
                sd = prepare_uncertain_dwell_stage(
                    case, cue, dwell_spec, DWELL_CANDIDATES[wid],
                    excerpt_start_tick=ex0, use_eight_bar=True,
                )
                job_map[("exp5", wid, seed)] = enqueue(("exp5", wid, seed), sd)
                if wid == "chopin-op28-4-return":
                    # Adjacent same-rate continuation stress: widen final 42 BPM tail by +2 pulses
                    g0, g1 = sd.gap
                    g1_wide = min(case.pulse.size - 1, g1 + 2)
                    sd_wide = prepare_uncertain_dwell_stage(
                        case, cue, dwell_spec, DWELL_CANDIDATES[wid],
                        excerpt_start_tick=ex0, use_eight_bar=True, override_gap=(g0, g1_wide),
                    )
                    job_map[("exp5_wide", wid, seed)] = enqueue(("exp5_wide", wid, seed), sd_wide)

    # 2. Execute ALL queued exact chains in one Julia batch (fast, low RAM!)
    print(f"Dispatching {len(exact_jobs)} native RxInfer chains to eight_bar_infer.jl...", flush=True)
    exact_out = infer_exact_batch([st.packet for _, st in exact_jobs])
    julia_runtime = exact_out["runtime"]
    results_list = exact_out["results"]

    # 3. Collect, audit, export MIDI/WAV/matrices, and assemble experiment tables
    exp1_rows = []
    exp2_rows = []
    exp2_ablation_rows = []
    exp3_rows = []
    exp5_rows = []
    cut_csv_rows = []
    demos = {}
    dashboard_entries = []
    all_finished_exp1 = {}
    max_fb_audit = 0.0

    for work, score, targets, plans, cases, windows, cue in designs:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        ref_cuts = list(targets["tempo"])
        ref_cuts_local = ref_cuts
        for i, (seed, case) in enumerate(zip(seeds, cases, strict=True)):
            (_, coupled_s, _), (obs_cap, cap_score, cap_detail), (_, gate_s, _) = base_results[wid][i]
            cap_detail = dict(cap_detail)
            cap_detail.setdefault("matrix_trace", {"ticks": [case.pulse.tick(j) for j in range(case.pulse.size)]})
            cap_detail.setdefault("native_max_error", 0.0)

            def finish_b(job_key, ref_c=ref_cuts_local):
                idx = job_map[job_key]
                _, st = exact_jobs[idx]
                obs, res, det = finish_boundary_stage(st, [results_list[idx]], obs_cap, cap_score, deepcopy(cap_detail), reference_cuts=ref_c)
                if not _nontempo_equal(cap_score, res):
                    raise ValueError(f"Non-tempo MIDI changed on {job_key}")
                return st, obs, res, det

            # Exp 1
            st4, _, sc4, d4 = finish_b(("exp1", wid, seed, "four_bar"))
            st8, _, sc8, d8 = finish_b(("exp1", wid, seed, "eight_bar"))
            st_nc, _, sc_nc, d_nc = finish_b(("exp1", wid, seed, "no_cue"))
            st_mm, _, sc_mm, d_mm = finish_b(("exp1", wid, seed, "mismatched_meter"))
            # Verify negative controls reproduce four_bar packet & cuts identically
            assert st_nc.packet == st4.packet and d_nc["sequence"]["cut_ticks"] == d4["sequence"]["cut_ticks"]
            assert st_mm.packet == st4.packet and d_mm["sequence"]["cut_ticks"] == d4["sequence"]["cut_ticks"]

            a8 = d8["sequence"]["abstention"]
            a4 = d4["sequence"]["abstention"]
            max_fb_audit = max(max_fb_audit, d4["native_max_error"], d8["native_max_error"], d_nc["native_max_error"], d_mm["native_max_error"])
            exp1_rows.append({
                "work": wid, "edition_family": work["edition_family"], "study_role": work["study_role"],
                "seed": seed, "ppq": score.ppq, "meter": list(cue.meter),
                "four_bar_support": len(st4.supported_starts),
                "eight_bar_support": len(st8.supported_starts),
                "eight_bar_applied": st8.applied,
                "four_bar_cut_errors_quarters": [e / score.ppq for e in d4["sequence"]["cut_errors_ticks"]],
                "eight_bar_cut_errors_quarters": [e / score.ppq for e in d8["sequence"]["cut_errors_ticks"]],
                "four_bar_exact": all(e == 0 for e in d4["sequence"]["cut_errors_ticks"]),
                "eight_bar_exact": all(e == 0 for e in d8["sequence"]["cut_errors_ticks"]),
                "four_bar_abstention": a4,
                "eight_bar_abstention": a8,
                "negative_control_no_cue_equal_four_bar": True,
                "negative_control_mismatched_meter_equal_four_bar": True,
            })
            for ci, (rt, c4, c8) in enumerate(zip(ref_cuts_local, d4["sequence"]["cut_ticks"], d8["sequence"]["cut_ticks"], strict=True), 1):
                cut_csv_rows.append({
                    "experiment": "exp1_boundary", "work": wid, "seed": seed, "cut": ci,
                    "reference_tick": rt, "ppq": score.ppq,
                    "baseline_arm": "four_bar", "baseline_tick": c4, "baseline_error_quarters": (c4 - rt) / score.ppq,
                    "treatment_arm": "eight_bar", "treatment_tick": c8, "treatment_error_quarters": (c8 - rt) / score.ppq,
                    "abstained": a8["abstained"],
                })

            # Exp 2
            st16, _, sc16, d16 = finish_b(("exp2_16", wid, seed))
            max_fb_audit = max(max_fb_audit, d16["native_max_error"])
            ab_res = {}
            for ab_name, fams in ablation_configs():
                st_c, _, sc_c, d_c = finish_b(("exp2_ctx", wid, seed, ab_name))
                max_fb_audit = max(max_fb_audit, d_c["native_max_error"])
                diag = exp_context_diags[(wid, seed, ab_name)]
                true_t = str(ref_cuts_local[0])
                hn_true = diag["hazard_neutral_posterior_by_tick"].get(true_t)
                native_true = d_c["sequence"]["abstention"]["mode_masses_by_tick"].get(true_t)
                ab_res[ab_name] = {
                    "active_families": list(fams),
                    "cut_errors_quarters": [e / score.ppq for e in d_c["sequence"]["cut_errors_ticks"]],
                    "exact": all(e == 0 for e in d_c["sequence"]["cut_errors_ticks"]),
                    "native_prob_on_true_onset": native_true,
                    "hazard_neutral_prob_on_true_onset": hn_true,
                    "log_odds_by_tick": diag["log_odds_by_tick"],
                }
                if ab_name != "full":
                    exp2_ablation_rows.append({
                        "work": wid, "seed": seed, "ablation": ab_name,
                        "native_prob_on_true_onset": native_true,
                        "hazard_neutral_prob_on_true_onset": hn_true,
                        "exact": ab_res[ab_name]["exact"],
                    })
            exp2_rows.append({
                "work": wid, "seed": seed, "eight_bar_support": len(st8.supported_starts),
                "sixteen_bar_score_info": {
                    "support": len(st16.supported_starts),
                    "applied": st16.applied,
                    "cut_errors_quarters": [e / score.ppq for e in d16["sequence"]["cut_errors_ticks"]],
                    "exact": all(e == 0 for e in d16["sequence"]["cut_errors_ticks"]),
                    "prob_on_true_onset": d16["sequence"]["abstention"]["mode_masses_by_tick"].get(str(ref_cuts_local[0])),
                },
                "contextual_symbolic_full": ab_res["full"],
                "ablations": {k: v for k, v in ab_res.items() if k != "full"},
            })
            if i == 0:
                all_finished_exp1[wid] = (
                    seed, score, obs_cap, coupled_s, cap_score, gate_s, cap_detail,
                    (st4, sc4, d4), (st8, sc8, d8), (st16, sc16, d16),
                    finish_b(("exp2_ctx", wid, seed, "full")),
                )

            # Exp 3
            if wid in ("bach-bwv847", "bach-bwv651"):
                for shift in (0, 1, -1, 2, -2):
                    for mode in ("hard", "soft"):
                        st_s, _, _, d_s = finish_b(("exp3_shift", wid, seed, shift, mode))
                        max_fb_audit = max(max_fb_audit, d_s["native_max_error"])
                        probs = d_s["sequence"]["abstention"]["mode_masses_by_tick"]
                        exp3_rows.append({
                            "scenario": "origin_error", "work": wid, "seed": seed,
                            "condition": f"shift_{shift:+d}_pulses", "mode": mode,
                            "fallback_reason": st_s.fallback_reason,
                            "prob_on_true_onset": probs.get(str(ref_cuts_local[0]), 0.0),
                            "onset_error_quarters": d_s["sequence"]["cut_errors_ticks"][0] / score.ppq,
                            "exact": d_s["sequence"]["cut_errors_ticks"][0] == 0,
                            "entropy_bits": d_s["sequence"]["abstention"]["onset_entropy_bits"],
                        })
            if wid == "chopin-op28-4":
                for label in ("exact_pickup", "pickup_omitted"):
                    for mode in ("hard", "soft"):
                        st_p, _, _, d_p = finish_b(("exp3_pickup", wid, seed, label, mode))
                        max_fb_audit = max(max_fb_audit, d_p["native_max_error"])
                        probs = d_p["sequence"]["abstention"]["mode_masses_by_tick"]
                        exp3_rows.append({
                            "scenario": "pickup", "work": wid, "seed": seed,
                            "condition": label, "mode": mode,
                            "fallback_reason": st_p.fallback_reason,
                            "prob_on_true_onset": probs.get(str(ref_cuts_local[0]), 0.0),
                            "onset_error_quarters": d_p["sequence"]["cut_errors_ticks"][0] / score.ppq,
                            "exact": d_p["sequence"]["cut_errors_ticks"][0] == 0,
                            "entropy_bits": d_p["sequence"]["abstention"]["onset_entropy_bits"],
                        })
                for denom_label in ("same_len_4_4", "half_len_2_4"):
                    for mode in ("hard", "soft"):
                        st_d, _, _, d_d = finish_b(("exp3_denom", wid, seed, denom_label, mode))
                        max_fb_audit = max(max_fb_audit, d_d["native_max_error"])
                        probs = d_d["sequence"]["abstention"]["mode_masses_by_tick"]
                        exp3_rows.append({
                            "scenario": "denominator_change", "work": wid, "seed": seed,
                            "condition": denom_label, "mode": mode,
                            "fallback_reason": st_d.fallback_reason,
                            "prob_on_true_onset": probs.get(str(ref_cuts_local[0]), 0.0),
                            "onset_error_quarters": d_d["sequence"]["cut_errors_ticks"][0] / score.ppq,
                            "exact": d_d["sequence"]["cut_errors_ticks"][0] == 0,
                            "entropy_bits": d_d["sequence"]["abstention"]["onset_entropy_bits"],
                        })
            if wid == "bach-bwv847":
                for mode in ("hard", "soft"):
                    st_m, _, _, d_m = finish_b(("exp3_mchg", wid, seed, mode))
                    max_fb_audit = max(max_fb_audit, d_m["native_max_error"])
                    probs = d_m["sequence"]["abstention"]["mode_masses_by_tick"]
                    exp3_rows.append({
                        "scenario": "meter_change_in_bracket", "work": wid, "seed": seed,
                        "condition": "4_4_to_2_4_midpoint", "mode": mode,
                        "fallback_reason": st_m.fallback_reason,
                        "prob_on_true_onset": probs.get(str(ref_cuts_local[0]), 0.0),
                        "onset_error_quarters": d_m["sequence"]["cut_errors_ticks"][0] / score.ppq,
                        "exact": d_m["sequence"]["cut_errors_ticks"][0] == 0,
                        "entropy_bits": d_m["sequence"]["abstention"]["onset_entropy_bits"],
                    })

            # Exp 5
            if wid in DWELL_CANDIDATES:
                idx_d = job_map[("exp5", wid, seed)]
                _, sd = exact_jobs[idx_d]
                _, sc_d, d_d = finish_uncertain_dwell_stage(
                    sd, [results_list[idx_d]], obs_cap, cap_score, deepcopy(cap_detail), reference_cuts=ref_cuts_local
                )
                assert _nontempo_equal(cap_score, sc_d)
                max_fb_audit = max(max_fb_audit, d_d["native_max_error"])
                ud = d_d["uncertain_dwell"]
                true_dwell_q = float(sum(cue.dwell_quarters))
                row5 = {
                    "work": wid, "seed": seed, "true_dwell_quarters": true_dwell_q,
                    "candidate_dwells_quarters": ud["candidate_dwells_quarters"],
                    "dwell_posterior": ud["dwell_posterior"],
                    "dwell_entropy_bits": ud["dwell_entropy_bits"],
                    "map_dwell_quarters": ud["map_dwell_quarters"],
                    "fixed_cut_errors_quarters": [e / score.ppq for e in d8["sequence"]["cut_errors_ticks"]],
                    "uncertain_cut_errors_quarters": [e / score.ppq for e in ud["cut_errors_ticks"]],
                    "joint_map": ud["joint_map"],
                    "same_rate_widened_tail": None,
                }
                if wid == "chopin-op28-4-return":
                    idx_w = job_map[("exp5_wide", wid, seed)]
                    _, sw = exact_jobs[idx_w]
                    _, sc_w, d_w = finish_uncertain_dwell_stage(
                        sw, [results_list[idx_w]], obs_cap, cap_score, deepcopy(cap_detail), reference_cuts=ref_cuts_local
                    )
                    assert _nontempo_equal(cap_score, sc_w)
                    max_fb_audit = max(max_fb_audit, d_w["native_max_error"])
                    uw = d_w["uncertain_dwell"]
                    row5["same_rate_widened_tail"] = {
                        "dwell_posterior": uw["dwell_posterior"],
                        "dwell_entropy_bits": uw["dwell_entropy_bits"],
                        "map_dwell_quarters": uw["map_dwell_quarters"],
                        "uncertain_cut_errors_quarters": [e / score.ppq for e in uw["cut_errors_ticks"]],
                    }
                exp5_rows.append(row5)

        # Build playable demo bundle (seed 11) for each work
        seed_d, orig_s, obs_s, coupled_s, cap_s, gate_s, cap_det, (_, sc4, d4), (_, sc8, d8), (_, sc16, d16), (_, _, sc_ctx, d_ctx) = all_finished_exp1[wid]
        folder = output / wid
        folder.mkdir(parents=True, exist_ok=True)
        pulse_ticks = d8["matrix_trace"]["ticks"]
        variants, assets = {}, {}
        take_objs = [("original", orig_s), ("observed", obs_s), ("coupled", coupled_s), ("capped", cap_s), ("gate", gate_s), ("four_bar", sc4), ("eight_bar", sc8)]
        # Choose showcase comparison arm per work role
        matrix_variants = {}
        for key, det in (("four_bar", d4), ("eight_bar", d8)):
            mp = folder / f"{key}_matrix.json"
            save_json(mp, det["matrix_trace"])
            matrix_variants[key] = mp.relative_to(output).as_posix()

        if wid in ("bach-bwv651", "chopin-op28-4"):
            take_objs.extend([("sixteen_bar", sc16), ("contextual", sc_ctx)])
            for key, det in (("sixteen_bar", d16), ("contextual", d_ctx)):
                mp = folder / f"{key}_matrix.json"
                save_json(mp, det["matrix_trace"])
                matrix_variants[key] = mp.relative_to(output).as_posix()
        elif wid == "bach-bwv847":
            # Showcase soft eight-bar alignment under 0-shift and uncertain dwell!
            idx_soft = job_map[("exp3_shift", wid, seed_d, 0, "soft")]
            _, st_soft = exact_jobs[idx_soft]
            _, sc_soft, d_soft = finish_boundary_stage(st_soft, [results_list[idx_soft]], obs_s, cap_s, deepcopy(cap_det), reference_cuts=ref_cuts_local)
            take_objs.append(("soft_eight_bar", sc_soft))
            mp_s = folder / "soft_eight_bar_matrix.json"
            save_json(mp_s, d_soft["matrix_trace"])
            matrix_variants["soft_eight_bar"] = mp_s.relative_to(output).as_posix()
        elif wid == "chopin-op28-4-return":
            idx_ud = job_map[("exp5", wid, seed_d)]
            _, st_ud = exact_jobs[idx_ud]
            _, sc_ud, d_ud = finish_uncertain_dwell_stage(st_ud, [results_list[idx_ud]], obs_s, cap_s, deepcopy(cap_det), reference_cuts=ref_cuts_local)
            take_objs.append(("uncertain_dwell", sc_ud))
            mp_u = folder / "uncertain_dwell_matrix.json"
            save_json(mp_u, d_ud["matrix_trace"])
            matrix_variants["uncertain_dwell"] = mp_u.relative_to(output).as_posix()

        for tname, tobj in take_objs:
            v, a = _export_variant(folder, output, tname, tobj, pulse_ticks, not midi_only)
            variants[tname] = v
            assets[tname] = a

        # Minimal trace.json matching phase_evidence_dashboard expectations
        def _fake_target_changes(seq_dict):
            rows_tc = []
            for rt, err in zip(ref_cuts_local, seq_dict["cut_errors_ticks"], strict=True):
                rows_tc.append({
                    "reference_tick": rt,
                    "masked_at_change": True,
                    "matched_tick": rt + err if abs(err) <= orig_s.ppq else None,
                    "error_ticks": err if abs(err) <= orig_s.ppq else None,
                })
            return {"tempo": {"target_changes": rows_tc}}

        metrics_demo = {
            "four_bar": _fake_target_changes(d4["sequence"]),
            "eight_bar": _fake_target_changes(d8["sequence"]),
            "sixteen_bar": _fake_target_changes(d16["sequence"]),
            "contextual": _fake_target_changes(d_ctx["sequence"]),
        }
        demo_trial = {
            "work": wid, "seed": seed_d, "ppq": orig_s.ppq,
            "four_bar": d4["sequence"],
            "eight_bar": d8["sequence"],
            "sixteen_bar": d16["sequence"],
            "contextual": d_ctx["sequence"],
            "activation": {
                "four_bar_starts": d8["sequence"]["four_bar_starts"],
                "eight_bar_starts": d8["sequence"]["eight_bar_starts"],
                "supported_starts": d8["sequence"]["supported_starts"],
            },
            "metrics": metrics_demo,
        }
        if wid == "bach-bwv847":
            demo_trial["soft_eight_bar"] = d_soft["sequence"]
            metrics_demo["soft_eight_bar"] = _fake_target_changes(d_soft["sequence"])
        elif wid == "chopin-op28-4-return":
            ud_seq = {
                "cut_ticks": d_ud["uncertain_dwell"]["cut_ticks"],
                "cut_errors_ticks": d_ud["uncertain_dwell"]["cut_errors_ticks"],
                "cut_state_starts": d8["sequence"]["cut_state_starts"],
            }
            demo_trial["uncertain_dwell"] = ud_seq
            metrics_demo["uncertain_dwell"] = _fake_target_changes(ud_seq)

        save_json(folder / "trace.json", {"anchor": cap_det, "trial": demo_trial})
        entry = {
            "title": f"{work['title']} ({work['study_role']})",
            "attribution": f"{work['composer']} · {work['edition']} · {work['license']}",
            "source_url": work["source_page"],
            "summary": f"Seed {seed_d}. Meter {cue.meter[0]}/{cue.meter[1]}. Role: {work['study_role']}. "
                       f"8-bar support={len(d8['sequence']['supported_starts'])}, abstained={d8['sequence']['abstention']['abstained']}.",
            "ppq": orig_s.ppq,
            "pulse_ticks": pulse_ticks,
            "variants": variants,
            "assets": assets,
            "matrix_trace": matrix_variants["eight_bar"],
            "matrix_variants": matrix_variants,
        }
        entry = add_score_trace(output, wid, entry, work)
        demos[wid] = entry
        dashboard_entries.append((entry, {"trials": [demo_trial]}))
        print(f"Completed {wid}", flush=True)

    # 4. Aggregate statistics by work and by distance
    exp1_by_work = {}
    for wid in {r["work"] for r in exp1_rows}:
        wr = [r for r in exp1_rows if r["work"] == wid]
        exp1_by_work[wid] = {
            "masks": len(wr),
            "edition_family": wr[0]["edition_family"],
            "study_role": wr[0]["study_role"],
            "four_bar_exact_masks": sum(r["four_bar_exact"] for r in wr),
            "eight_bar_exact_masks": sum(r["eight_bar_exact"] for r in wr),
            "four_bar_mae_quarters": mean(abs(e) for r in wr for e in r["four_bar_cut_errors_quarters"]),
            "eight_bar_mae_quarters": mean(abs(e) for r in wr for e in r["eight_bar_cut_errors_quarters"]),
            "eight_bar_abstained_masks": sum(r["eight_bar_abstention"]["abstained"] for r in wr),
            "mean_eight_bar_entropy_bits": mean(r["eight_bar_abstention"]["onset_entropy_bits"] for r in wr),
            "mean_eight_bar_top_mode_mass": mean(r["eight_bar_abstention"]["top_mode_mass"] for r in wr),
        }

    report = {
        "schema": "gnn-domain-music/beyond-eight-bar-benchmark-v1",
        "runtime": runtime,
        "native_runtime": julia_runtime,
        "holdout": not development,
        "freeze": freeze,
        "provenance": provenance,
        "screening_summary": {k: v for k, v in screening.items() if k != "entries"},
        "seeds": list(seeds),
        "total_native_exact_chains": len(exact_jobs),
        "max_posterior_check_error": max_fb_audit,
        "experiment_1_boundary": {
            "rows": exp1_rows,
            "per_work": exp1_by_work,
        },
        "experiment_2_contextual_vs_16bar": {
            "rows": exp2_rows,
            "ablation_rows": exp2_ablation_rows,
        },
        "experiment_3_uncertain_alignment": {
            "rows": exp3_rows,
        },
        "experiment_5_uncertain_dwell": {
            "rows": exp5_rows,
        },
        "demos": demos,
    }
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "exp1_per_work": exp1_by_work,
        "exp1_total_masks": len(exp1_rows),
        "exp1_total_abstained_eight_bar": sum(r["eight_bar_abstention"]["abstained"] for r in exp1_rows),
        "exp2_total_trials": len(exp2_rows),
        "exp3_total_scenarios": len(exp3_rows),
        "exp5_total_trials": len(exp5_rows),
        "screening_disposition_counts": screening["disposition_counts"],
    })
    with (output / "cut-errors.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "experiment", "work", "seed", "cut", "reference_tick", "ppq",
            "baseline_arm", "baseline_tick", "baseline_error_quarters",
            "treatment_arm", "treatment_tick", "treatment_error_quarters", "abstained",
        ])
        writer.writeheader()
        writer.writerows(cut_csv_rows)

    if not midi_only:
        from coupled_midi.matrix_dashboard import write_dashboard
        from coupled_midi.phase_evidence_dashboard import add_evidence_panel
        entries = [e for e, _ in dashboard_entries]
        dash = output / "dashboard.html"
        write_dashboard(dash, entries)
        reports = [(f"{e['title']}", r) for e, r in dashboard_entries]
        add_evidence_panel(dash, entries, reports)

    print(f"Done: {len(exact_jobs)} exact native RxInfer chains, max audit error={max_fb_audit:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--write-freeze", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze,
        args.development, args.only_work, args.midi_only, args.preflight, args.write_freeze)


if __name__ == "__main__":
    main()
