"""Comprehensive flat-prior, soft-alignment, sub-grid pickup, and calibrated-dwell benchmark."""

import argparse
from copy import deepcopy
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

from coupled_midi.benchmark import BASELINE, HERE, verify_mask
from coupled_midi.beyond_eight_bar import load_boundary_model, prepare_boundary_stage
from coupled_midi.beyond_eight_bar_source import read_beyond_eight_bar_cue
from coupled_midi.calibrated_dwell import (
    load_calibrated_dwell_model, prepare_calibrated_dwell_stage, summarize_calibrated_dwell,
)
from coupled_midi.contextual_disambiguation import (
    FEATURE_FAMILIES, ablation_configs, load_contextual_model, prepare_contextual_stage,
)
from coupled_midi.eight_bar_source import publisher_sequence
from coupled_midi.flat_prior import (
    load_flat_onset_model, load_flat_soft_model, prepare_flat_contextual_stage,
    prepare_flat_soft_alignment_stage, summarize_flat_result,
)
from coupled_midi.flat_prior_source import read_flat_prior_cue
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from coupled_midi.uncertain_alignment import (
    inject_meter_change, load_soft_alignment_model, prepare_soft_alignment_stage,
)
from real_midi.audition import Timeline, write_wav
from real_midi.engine import Grid, build_case, clock_series, load_models, prepare
from real_midi.score import Tempo, write_score
from real_midi.study import load_work, parse_seeds, save_json, sha
from run import PROJECT

SEMI_MARKOV_WORKER = HERE / "semi_markov_infer.jl"
DEFAULT_FREEZE = HERE / "flat-prior-protocol.json"

# Historical extended-bracket comparators (read-only; NEVER pooled with fresh metrics!)
HISTORICAL_EXTENDED = {
    "schumann-op25-24": {"excerpt": [1920, 11520], "windows": {"11": [[3456, 10368]], "29": [[3264, 10560]], "47": [[3072, 10752]]}},
    "schubert-d328": {"excerpt": [192000, 208896], "windows": {"11": [[193536, 207744]], "29": [[193344, 207936]], "47": [[193152, 208128]]}},
}

DWELL_SETS = {
    "bach-bwv651": [0.5, 1.0, 1.5, 2.0],
    "bach-bwv847": [2.0, 3.0, 4.0, 5.0],
    "chopin-op28-4-return": [1.0, 1.5, 2.0, 2.5, 3.0],
    "schumann-op48-5": [0.5, 1.0, 1.5, 2.0],
}

CAL_MODES = (
    ("geom_attack", "geometric", "uniform", False),
    ("flat_attack", "flat", "uniform", False),
    ("flat_symbolic_exit", "flat", "uniform", True),
    ("flat_metric_symbolic", "flat", "metric", True),
)


def infer_semi_markov_batch(packets):
    if not packets:
        return {"runtime": None, "results": []}
    proc = subprocess.run(
        [os.environ.get("JULIA", "julia"), "--startup-file=no", f"--project={PROJECT}", str(SEMI_MARKOV_WORKER)],
        input=json.dumps({"models": packets}, allow_nan=False),
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return json.loads(proc.stdout)


def _rebuild_case_on_grid(score, base_specs, plan, seed, windows_abs, excerpt_start, steps_per_quarter):
    """Build a Case on an arbitrary pulse grid (e.g. steps=4 sixteenth notes) without editing real_midi."""
    base_case = prepare(score, base_specs, plan, "change_gap", seed)
    pulse = Grid(score.ppq, score.end, steps_per_quarter)
    visible = [
        not any(b <= excerpt_start + pulse.tick(i) < e for b, e in windows_abs)
        for i in range(pulse.size)
    ]
    clocks = {
        "tempo": {
            "truth": [e.us_per_quarter for e in clock_series(score.tempos, pulse)],
            "visible": visible,
        },
        "meter": {
            "truth": [[e.numerator, e.denominator] for e in clock_series(score.meters, pulse)],
            "visible": [True] * pulse.size,
        },
    }
    return build_case(score, base_specs, base_case.notes, pulse, base_case.truth, base_case.cues, clocks)


def _cue_from_historical_eight_bar(path, expected_sha, record):
    from coupled_midi.beyond_eight_bar_source import BeyondEightBarCue
    four_bar, elapsed = publisher_sequence(path, expected_sha, record)
    bl = four_bar.cycle.bar.cycle
    return BeyondEightBarCue(
        meter=four_bar.cycle.bar.meter, bar_length=bl,
        rates_bpm=tuple(float(x) for x in record["rates_bpm"]),
        dwell_quarters=four_bar.cycle.bar.sequence[1],
        elapsed_quarters=elapsed,
        quarter_phase=elapsed % 1, bar_phase=elapsed % bl,
        two_bar_phase=elapsed % (2 * bl), four_bar_phase=elapsed % (4 * bl),
        eight_bar_phase=elapsed % (8 * bl), sixteen_bar_phase=elapsed % (16 * bl),
    )


def _apply_cuts_to_score(before, case, gap, rates, cut_ticks):
    lo, hi = case.pulse.tick(gap[0]), case.pulse.tick(gap[1])
    tmap = {e.tick: e.us_per_quarter for e in before.tempos if not lo <= e.tick < hi}
    for tick, bpm in zip(cut_ticks[:-1], rates[1:-1], strict=True):
        tmap[tick] = round(60_000_000 / bpm)
    tmap[cut_ticks[-1]] = case.tempo["truth"][gap[1]]
    events = []
    for tick, rate in sorted(tmap.items()):
        if not events or events[-1].us_per_quarter != rate:
            events.append(Tempo(tick, rate))
    return replace(before, tempos=tuple(events))


def _export_media(folder, out_root, name, take, pulse_ticks, render_audio):
    midi = folder / f"{name}.mid"
    write_score(midi, take)
    tl = Timeline.from_score(take)
    v = {"midi": midi.relative_to(out_root).as_posix(), "pulse_seconds": [tl.time(t) for t in pulse_ticks], "duration_seconds": tl.time(take.end)}
    a = {"midi_sha256": sha(midi), "notes": len(take.notes), "tempo_events": len(take.tempos), "meter_events": len(take.meters)}
    if render_audio:
        wav = folder / f"{name}.wav"
        write_wav(wav, take)
        v["audio"] = wav.relative_to(out_root).as_posix()
        a["wav_sha256"] = sha(wav)
    return v, a


def freeze_paths():
    root = HERE.parent
    return [
        HERE / "eight-bar-protocol.json",
        HERE / "beyond-eight-bar-protocol.json",
        Path(__file__),
        HERE / "flat_prior_source.py",
        HERE / "flat_prior.py",
        HERE / "calibrated_dwell.py",
        SEMI_MARKOV_WORKER,
        HERE / "models/flat_onset_prior.gnn.md",
        HERE / "models/flat_soft_alignment.gnn.md",
        HERE / "models/calibrated_dwell.gnn.md",
        PROJECT / "Project.toml",
        PROJECT / "Manifest.toml",
        root / "real_midi/flat_prior_challenge/provenance.json",
        root / "real_midi/flat_prior_challenge/enrollment.json",
        root / "real_midi/flat_prior_challenge/screening.json",
        root / "real_midi/flat_prior_challenge/README.md",
        root / "real_midi/flat_prior_challenge/schumann-op48-5.ly",
        root / "real_midi/flat_prior_challenge/schumann-op48-5.mid",
    ]


def write_freeze(path, seeds):
    root = HERE.parent
    payload = {
        "schema": "gnn-domain-music/flat-prior-protocol-v1",
        "parent_protocols": [
            {"path": "coupled_midi/eight-bar-protocol.json", "sha256": sha(HERE / "eight-bar-protocol.json")},
            {"path": "coupled_midi/beyond-eight-bar-protocol.json", "sha256": sha(HERE / "beyond-eight-bar-protocol.json")},
        ],
        "seeds": list(seeds),
        "sha256": {p.relative_to(root).as_posix(): sha(p) for p in freeze_paths()},
    }
    save_json(path, payload)
    return payload


def check_freeze(path, seeds):
    root = HERE.parent
    data = json.loads(Path(path).read_bytes())
    assert list(data["seeds"]) == list(seeds)
    for rel, expected in data["sha256"].items():
        actual = sha(root / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _load_study_items(base_specs, seeds):
    """Load fresh items (beyond_eight_bar + flat_prior_challenge) and historical extended comparators separately."""
    fresh = []
    # 1. Fresh beyond_eight_bar works (steps=2)
    b8_dir = BASELINE / "beyond_eight_bar"
    b8_prov = json.loads((b8_dir / "provenance.json").read_bytes())
    for work in b8_prov["works"]:
        score, targets = load_work(b8_dir, work)
        cue = read_beyond_eight_bar_cue(b8_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
        cases = []
        for seed in seeds:
            plan = mask_plan(work, score, targets, seed)
            case, _ = registered_case(work, score, base_specs, plan, seed)
            verify_mask(case, targets)
            cases.append((seed, case))
        fresh.append(("fresh", work, score, list(targets["tempo"]), cue, cases, 2))

    # 2. Fresh schumann-op48-5 on exact sixteenth-note grid (steps=4)
    fp_dir = BASELINE / "flat_prior_challenge"
    fp_prov = json.loads((fp_dir / "provenance.json").read_bytes())
    w_s48 = fp_prov["works"][0]
    sc_s48, tgt_s48 = load_work(fp_dir, w_s48)
    cue_s48 = read_flat_prior_cue(fp_dir / w_s48["score_source_file"], w_s48["score_source_sha256"], w_s48["sequence_cue"])
    cases_s48 = []
    cases_s48_sub = []
    for seed in seeds:
        plan = mask_plan(w_s48, sc_s48, tgt_s48, seed)
        win = w_s48["tempo_windows"][str(seed)]
        c4 = _rebuild_case_on_grid(sc_s48, base_specs, plan, seed, win, w_s48["excerpt"][0], 4)
        c2 = _rebuild_case_on_grid(sc_s48, base_specs, plan, seed, win, w_s48["excerpt"][0], 2)
        cases_s48.append((seed, c4))
        cases_s48_sub.append((seed, c2))
    fresh.append(("fresh", w_s48, sc_s48, list(tgt_s48["tempo"]), cue_s48, cases_s48, 4))

    # 3. Historical extended-bracket comparators (read-only, separate cohort!)
    hist = []
    e8_dir = BASELINE / "eight_bar_challenge"
    e8_prov = json.loads((e8_dir / "provenance.json").read_bytes())
    for work in e8_prov["works"]:
        if work["id"] not in HISTORICAL_EXTENDED:
            continue
        ext = HISTORICAL_EXTENDED[work["id"]]
        w_copy = deepcopy(work)
        w_copy["excerpt"] = ext["excerpt"]
        w_copy["tempo_windows"] = ext["windows"]
        sc_h, tgt_h = load_work(e8_dir, w_copy)
        cue_h = _cue_from_historical_eight_bar(e8_dir / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"])
        cases_h = []
        for seed in seeds:
            plan = mask_plan(w_copy, sc_h, tgt_h, seed)
            case, _ = registered_case(w_copy, sc_h, base_specs, plan, seed)
            cases_h.append((seed, case))
        hist.append(("historical_extended_comparator", w_copy, sc_h, list(tgt_h["tempo"]), cue_h, cases_h, 2))
    return fresh, hist, cases_s48_sub


def run(output, seeds, freeze_path, development, midi_only, preflight, write_freeze_flag):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return

    freeze = None if development else check_freeze(freeze_path, seeds)
    base_specs = load_models(BASELINE / "models")
    bspec = load_boundary_model()
    cspec = load_contextual_model()
    fspec = load_flat_onset_model()
    sspec = load_soft_alignment_model()
    fsoft_spec = load_flat_soft_model()
    cd_spec = load_calibrated_dwell_model()

    fresh, hist, cases_s48_sub = _load_study_items(base_specs, seeds)
    all_items = fresh + hist
    output.mkdir(parents=True, exist_ok=True)

    if preflight:
        out_pf = {}
        for cohort, work, sc, ref_cuts, cue, cases, steps in all_items:
            rows = []
            for seed, case in cases:
                st_f = prepare_flat_contextual_stage(case, cue, fspec, excerpt_start_tick=work["excerpt"][0], use_contextual=False)
                rows.append({"seed": seed, "cohort": cohort, "steps": steps, "eight_bar_count": len(st_f.supported_starts),
                             "eight_bar_ticks": [case.pulse.tick(t) for t in st_f.supported_starts]})
            out_pf[work["id"]] = rows
        save_json(output / "support.json", {"freeze": freeze, "works": dict(sorted(out_pf.items()))})
        print(f"Preflight OK for {len(all_items)} excerpts.")
        return

    jobs = []
    job_map = {}

    def enqueue(key, stage, ref_cuts, kind):
        idx = len(jobs)
        jobs.append((key, stage, ref_cuts, kind))
        job_map[key] = idx
        return idx

    for cohort, work, sc, ref_cuts, cue, cases, steps in all_items:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        for seed, case in cases:
            # Exp A: geometric_8b vs flat_8b vs flat_contextual (+ 9 ablations) vs 16b score-info
            if wid != "schumann-op48-5" or steps == 4:
                st_g8 = prepare_boundary_stage(case, cue, bspec, "eight_bar", excerpt_start_tick=ex0)
                enqueue(("expA_g8", wid, seed), st_g8, ref_cuts, "geom")
                st_16 = prepare_boundary_stage(case, cue, bspec, "sixteen_bar", excerpt_start_tick=ex0)
                enqueue(("expA_16", wid, seed), st_16, ref_cuts, "geom")
                st_f8 = prepare_flat_contextual_stage(case, cue, fspec, excerpt_start_tick=ex0, use_contextual=False)
                enqueue(("expA_f8", wid, seed), st_f8, ref_cuts, "flat")
                for ab_name, fams in ablation_configs():
                    st_fc = prepare_flat_contextual_stage(case, cue, fspec, excerpt_start_tick=ex0, active_families=fams, use_contextual=True)
                    enqueue(("expA_fc", wid, seed, ab_name), st_fc, ref_cuts, "flat")

            # Exp B: hard vs geom_soft vs flat_soft
            if wid == "bach-bwv847":
                for shift in (0, 1, -1, 2, -2):
                    enqueue(("expB_h", wid, seed, shift), prepare_soft_alignment_stage(case, cue, bspec, sspec, excerpt_start_tick=ex0, origin_shift_pulses=shift, mode="hard"), ref_cuts, "geom")
                    enqueue(("expB_gs", wid, seed, shift), prepare_soft_alignment_stage(case, cue, bspec, sspec, excerpt_start_tick=ex0, origin_shift_pulses=shift, mode="soft"), ref_cuts, "geom")
                    enqueue(("expB_fs", wid, seed, shift), prepare_flat_soft_alignment_stage(case, cue, fsoft_spec, excerpt_start_tick=ex0, origin_shift_pulses=shift), ref_cuts, "flat")
                mc_case = inject_meter_change(case, (2, 4))
                enqueue(("expB_mc_h", wid, seed), prepare_soft_alignment_stage(mc_case, cue, bspec, sspec, excerpt_start_tick=ex0, mode="hard"), ref_cuts, "geom")
                enqueue(("expB_mc_fs", wid, seed), prepare_flat_soft_alignment_stage(mc_case, cue, fsoft_spec, excerpt_start_tick=ex0), ref_cuts, "flat")
            elif wid == "chopin-op28-4":
                for lbl, shift in (("exact_pickup", 0), ("pickup_omitted", -2)):
                    enqueue(("expB_pk_h", wid, seed, lbl), prepare_soft_alignment_stage(case, cue, bspec, sspec, excerpt_start_tick=ex0, origin_shift_pulses=shift, mode="hard"), ref_cuts, "geom")
                    enqueue(("expB_pk_fs", wid, seed, lbl), prepare_flat_soft_alignment_stage(case, cue, fsoft_spec, excerpt_start_tick=ex0, origin_shift_pulses=shift), ref_cuts, "flat")

            # Exp C: 2x2 calibrated dwell ablation
            if wid in DWELL_SETS:
                for mname, op_m, dp_m, use_ex in CAL_MODES:
                    st_cd = prepare_calibrated_dwell_stage(
                        case, cue, cd_spec, DWELL_SETS[wid],
                        excerpt_start_tick=ex0, onset_prior_mode=op_m, dwell_prior_mode=dp_m,
                        use_symbolic_exit=use_ex, mode_name=mname,
                    )
                    enqueue(("expC", wid, seed, mname), st_cd, ref_cuts, "dwell")
                if wid == "chopin-op28-4-return":
                    g0, g1 = st_cd.gap
                    g1_w = min(case.pulse.size - 1, g1 + 2)
                    for mname, op_m, dp_m, use_ex in CAL_MODES:
                        st_w = prepare_calibrated_dwell_stage(
                            case, cue, cd_spec, DWELL_SETS[wid],
                            excerpt_start_tick=ex0, onset_prior_mode=op_m, dwell_prior_mode=dp_m,
                            use_symbolic_exit=use_ex, mode_name=mname, override_gap=(g0, g1_w),
                        )
                        enqueue(("expC_wide", wid, seed, mname), st_w, ref_cuts, "dwell")

    # Sub-grid pickup stress on schumann-op48-5 (steps=2, 192 ticks/pulse — cuts fall HALFWAY between pulses!)
    w_s48 = next(w for _, w, _, _, _, _, _ in fresh if w["id"] == "schumann-op48-5")
    cue_s48 = next(c for _, w, _, _, c, _, _ in fresh if w["id"] == "schumann-op48-5")
    ref_s48 = next(r for _, w, _, r, _, _, _ in fresh if w["id"] == "schumann-op48-5")
    for seed, c2 in cases_s48_sub:
        enqueue(("expB_subgrid", "schumann-op48-5", seed),
                prepare_flat_soft_alignment_stage(c2, cue_s48, fsoft_spec, excerpt_start_tick=w_s48["excerpt"][0]),
                ref_s48, "flat")

    print(f"Dispatching {len(jobs)} native RxInfer chains to semi_markov_infer.jl...", flush=True)
    raw_out = infer_semi_markov_batch([st.packet for _, st, _, _ in jobs])
    julia_runtime = raw_out["runtime"]
    posteriors = [r["posterior"] for r in raw_out["results"]]

    # Collect results deterministically (sorted keys everywhere!)
    expA_rows, expA_ablation_rows = [], []
    expB_rows, expC_rows, csv_rows = [], [], []
    max_err = 0.0
    demos = {}

    for cohort, work, sc, ref_cuts, cue, cases, steps in all_items:
        wid = work["id"]
        for seed, case in cases:
            # Exp A
            r_g8 = summarize_flat_result(jobs[job_map[("expA_g8", wid, seed)]][1], posteriors[job_map[("expA_g8", wid, seed)]], ref_cuts)
            r_16 = summarize_flat_result(jobs[job_map[("expA_16", wid, seed)]][1], posteriors[job_map[("expA_16", wid, seed)]], ref_cuts)
            r_f8 = summarize_flat_result(jobs[job_map[("expA_f8", wid, seed)]][1], posteriors[job_map[("expA_f8", wid, seed)]], ref_cuts)
            r_fc_full = summarize_flat_result(jobs[job_map[("expA_fc", wid, seed, "full")]][1], posteriors[job_map[("expA_fc", wid, seed, "full")]], ref_cuts)
            max_err = max(max_err, r_g8["native_max_error"], r_16["native_max_error"], r_f8["native_max_error"], r_fc_full["native_max_error"])

            abl = {}
            for ab_name, fams in ablation_configs():
                ra = summarize_flat_result(jobs[job_map[("expA_fc", wid, seed, ab_name)]][1], posteriors[job_map[("expA_fc", wid, seed, ab_name)]], ref_cuts)
                max_err = max(max_err, ra["native_max_error"])
                abl[ab_name] = {
                    "exact": ra["exact"],
                    "cut_errors_quarters": ra["cut_errors_quarters"],
                    "prob_on_true_onset": ra["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
                    "entropy_bits": ra["entropy_bits"],
                }
                if ab_name != "full":
                    expA_ablation_rows.append({"cohort": cohort, "work": wid, "seed": seed, "ablation": ab_name, **abl[ab_name]})

            expA_rows.append({
                "cohort": cohort, "work": wid, "seed": seed, "steps_per_quarter": steps,
                "eight_bar_support": len(jobs[job_map[("expA_f8", wid, seed)]][1].supported_starts),
                "geometric_eight_bar": {"exact": r_g8["exact"], "cut_errors_quarters": r_g8["cut_errors_quarters"], "prob_on_true_onset": r_g8["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "top_mode_mass": r_g8["top_mode_mass"]},
                "flat_eight_bar": {"exact": r_f8["exact"], "cut_errors_quarters": r_f8["cut_errors_quarters"], "prob_on_true_onset": r_f8["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "entropy_bits": r_f8["entropy_bits"]},
                "flat_contextual_full": {"exact": r_fc_full["exact"], "cut_errors_quarters": r_fc_full["cut_errors_quarters"], "prob_on_true_onset": r_fc_full["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "entropy_bits": r_fc_full["entropy_bits"]},
                "sixteen_bar_control": {"exact": r_16["exact"], "cut_errors_quarters": r_16["cut_errors_quarters"], "prob_on_true_onset": r_16["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0)},
                "ablations": {k: abl[k] for k in sorted(abl) if k != "full"},
            })
            csv_rows.append({
                "cohort": cohort, "work": wid, "seed": seed,
                "geom_8b_onset_err_q": r_g8["cut_errors_quarters"][0],
                "flat_8b_onset_err_q": r_f8["cut_errors_quarters"][0],
                "flat_ctx_onset_err_q": r_fc_full["cut_errors_quarters"][0],
                "sixteen_bar_onset_err_q": r_16["cut_errors_quarters"][0],
                "geom_8b_p_true": r_g8["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
                "flat_8b_p_true": r_f8["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
                "flat_ctx_p_true": r_fc_full["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0),
            })

            # Exp B
            if wid == "bach-bwv847":
                for shift in (0, 1, -1, 2, -2):
                    for mode, prefix in (("hard", "expB_h"), ("geom_soft", "expB_gs"), ("flat_soft", "expB_fs")):
                        idx = job_map[(prefix, wid, seed, shift)]
                        rb = summarize_flat_result(jobs[idx][1], posteriors[idx], ref_cuts)
                        max_err = max(max_err, rb["native_max_error"])
                        expB_rows.append({"scenario": "origin_error", "work": wid, "seed": seed, "condition": f"shift_{shift:+d}_pulses", "mode": mode,
                                          "p_true": rb["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "onset_err_q": rb["cut_errors_quarters"][0],
                                          "exact": rb["exact"], "entropy_bits": rb["entropy_bits"], "fallback": rb["fallback_reason"]})
                for mode, prefix in (("hard", "expB_mc_h"), ("flat_soft", "expB_mc_fs")):
                    idx = job_map[(prefix, wid, seed)]
                    rb = summarize_flat_result(jobs[idx][1], posteriors[idx], ref_cuts)
                    max_err = max(max_err, rb["native_max_error"])
                    expB_rows.append({"scenario": "meter_change", "work": wid, "seed": seed, "condition": "4_4_to_2_4", "mode": mode,
                                      "p_true": rb["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "onset_err_q": rb["cut_errors_quarters"][0],
                                      "exact": rb["exact"], "entropy_bits": rb["entropy_bits"], "fallback": rb["fallback_reason"]})
            elif wid == "chopin-op28-4":
                for lbl in ("exact_pickup", "pickup_omitted"):
                    for mode, prefix in (("hard", "expB_pk_h"), ("flat_soft", "expB_pk_fs")):
                        idx = job_map[(prefix, wid, seed, lbl)]
                        rb = summarize_flat_result(jobs[idx][1], posteriors[idx], ref_cuts)
                        max_err = max(max_err, rb["native_max_error"])
                        expB_rows.append({"scenario": "pickup", "work": wid, "seed": seed, "condition": lbl, "mode": mode,
                                          "p_true": rb["mode_masses_by_tick"].get(str(ref_cuts[0]), 0.0), "onset_err_q": rb["cut_errors_quarters"][0],
                                          "exact": rb["exact"], "entropy_bits": rb["entropy_bits"], "fallback": rb["fallback_reason"]})

            # Exp C
            if wid in DWELL_SETS:
                for mname, _, _, _ in CAL_MODES:
                    idx = job_map[("expC", wid, seed, mname)]
                    rc = summarize_calibrated_dwell(jobs[idx][1], posteriors[idx], [ref_cuts[0], ref_cuts[-1]])
                    max_err = max(max_err, rc["native_max_error"])
                    entry_c = {"work": wid, "seed": seed, "true_dwell_q": float(sum(cue.dwell_quarters)), "widened_tail": False, **rc}
                    expC_rows.append(entry_c)
                    if wid == "chopin-op28-4-return":
                        iw = job_map[("expC_wide", wid, seed, mname)]
                        rcw = summarize_calibrated_dwell(jobs[iw][1], posteriors[iw], [ref_cuts[0], ref_cuts[-1]])
                        max_err = max(max_err, rcw["native_max_error"])
                        expC_rows.append({"work": wid, "seed": seed, "true_dwell_q": float(sum(cue.dwell_quarters)), "widened_tail": True, **rcw})

        # Demo bundle for seed 11 on fresh alias works + schumann-op48-5
        if cohort == "fresh" and wid in ("bach-bwv651", "chopin-op28-4", "bach-bwv847", "schumann-op48-5"):
            seed_d, case_d = cases[0]
            folder = output / wid
            folder.mkdir(parents=True, exist_ok=True)
            st_f8 = jobs[job_map[("expA_f8", wid, seed_d)]][1]
            st_fc = jobs[job_map[("expA_fc", wid, seed_d, "full")]][1]
            r_f8 = summarize_flat_result(st_f8, posteriors[job_map[("expA_f8", wid, seed_d)]], ref_cuts)
            r_fc = summarize_flat_result(st_fc, posteriors[job_map[("expA_fc", wid, seed_d, "full")]], ref_cuts)
            obs_sc = _apply_cuts_to_score(sc, case_d, st_f8.gap, cue.rates_bpm, r_f8["cut_ticks"])
            sc_f8 = _apply_cuts_to_score(sc, case_d, st_f8.gap, cue.rates_bpm, r_f8["cut_ticks"])
            sc_fc = _apply_cuts_to_score(sc, case_d, st_fc.gap, cue.rates_bpm, r_fc["cut_ticks"])
            pulse_ticks = r_f8["trace"]["ticks"]
            variants, assets = {}, {}
            for tn, to in (("original", sc), ("observed", obs_sc), ("coupled", sc_f8), ("capped", sc_f8), ("gate", sc_f8), ("flat_eight_bar", sc_f8), ("flat_contextual", sc_fc)):
                v, a = _export_media(folder, output, tn, to, pulse_ticks, not midi_only)
                variants[tn] = v
                assets[tn] = a
            save_json(folder / "flat_eight_bar_matrix.json", r_f8["trace"])
            save_json(folder / "flat_contextual_matrix.json", r_fc["trace"])
            def _tc(errs):
                return {"tempo": {"target_changes": [
                    {"reference_tick": rt, "masked_at_change": True,
                     "matched_tick": rt + e if abs(e) <= sc.ppq else None,
                     "error_ticks": e if abs(e) <= sc.ppq else None}
                    for rt, e in zip(ref_cuts, errs, strict=True)
                ]}}
            trial = {
                "work": wid, "seed": seed_d, "ppq": sc.ppq,
                "flat_eight_bar": {"cut_ticks": r_f8["cut_ticks"], "cut_errors_ticks": r_f8["cut_errors_ticks"], "cut_state_starts": st_f8.cut_states},
                "flat_contextual": {"cut_ticks": r_fc["cut_ticks"], "cut_errors_ticks": r_fc["cut_errors_ticks"], "cut_state_starts": st_fc.cut_states},
                "activation": {"eight_bar_starts": st_f8.supported_starts, "supported_starts": st_fc.supported_starts},
                "metrics": {"flat_eight_bar": _tc(r_f8["cut_errors_ticks"]), "flat_contextual": _tc(r_fc["cut_errors_ticks"])},
            }
            save_json(folder / "trace.json", {"trial": trial})
            demos[wid] = {
                "title": f"{work['title']} (flat-prior {steps}p/q)",
                "attribution": f"{work['composer']} · {work['license']}",
                "source_url": work["source_page"],
                "summary": f"Seed {seed_d}. Flat 8b p(true)={r_f8['mode_masses_by_tick'].get(str(ref_cuts[0]), 0.0):.3f} → Flat contextual p(true)={r_fc['mode_masses_by_tick'].get(str(ref_cuts[0]), 0.0):.3f}.",
                "ppq": sc.ppq, "pulse_ticks": pulse_ticks,
                "variants": variants, "assets": assets,
                "matrix_trace": f"{wid}/flat_contextual_matrix.json",
                "matrix_variants": {"flat_eight_bar": f"{wid}/flat_eight_bar_matrix.json", "flat_contextual": f"{wid}/flat_contextual_matrix.json"},
                "trial": trial,
            }

    # Sub-grid stress summaries
    subgrid_rows = []
    for seed, c2 in cases_s48_sub:
        idx = job_map[("expB_subgrid", "schumann-op48-5", seed)]
        rs = summarize_flat_result(jobs[idx][1], posteriors[idx], ref_s48)
        max_err = max(max_err, rs["native_max_error"])
        # Closest pulse to true 15264 (7584 excerpt-local) on steps=2 grid
        subgrid_rows.append({"work": "schumann-op48-5", "seed": seed, "steps_per_quarter": 2,
                             "onset_err_quarters": rs["cut_errors_quarters"][0],
                             "entropy_bits": rs["entropy_bits"], "fallback": rs["fallback_reason"]})

    # Separate cohort summaries (sorted deterministically!)
    def _summarize_cohort(cohort_name):
        rows = [r for r in expA_rows if r["cohort"] == cohort_name]
        by_w = {}
        for wid in sorted({r["work"] for r in rows}):
            wr = [r for r in rows if r["work"] == wid]
            by_w[wid] = {
                "masks": len(wr),
                "geom_8b_exact": sum(r["geometric_eight_bar"]["exact"] for r in wr),
                "flat_8b_exact": sum(r["flat_eight_bar"]["exact"] for r in wr),
                "flat_ctx_exact": sum(r["flat_contextual_full"]["exact"] for r in wr),
                "sixteen_bar_exact": sum(r["sixteen_bar_control"]["exact"] for r in wr),
                "mean_geom_8b_p_true": mean(r["geometric_eight_bar"]["prob_on_true_onset"] for r in wr),
                "mean_flat_8b_p_true": mean(r["flat_eight_bar"]["prob_on_true_onset"] for r in wr),
                "mean_flat_ctx_p_true": mean(r["flat_contextual_full"]["prob_on_true_onset"] for r in wr),
            }
        return by_w

    report = {
        "schema": "gnn-domain-music/flat-prior-benchmark-v1",
        "native_runtime": julia_runtime,
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_exact_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_err,
        "experiment_A_fresh_per_work": _summarize_cohort("fresh"),
        "experiment_A_historical_extended_comparators": _summarize_cohort("historical_extended_comparator"),
        "experiment_A_rows": expA_rows,
        "experiment_A_ablation_rows": expA_ablation_rows,
        "experiment_B_soft_alignment_rows": expB_rows,
        "experiment_B_subgrid_pickup_rows": subgrid_rows,
        "experiment_C_calibrated_dwell_rows": expC_rows,
        "demos": {k: {fk: fv for fk, fv in demos[k].items() if fk != "trial"} for k in sorted(demos)},
    }
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_exact_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_err,
        "fresh_per_work": report["experiment_A_fresh_per_work"],
        "historical_extended_comparators": report["experiment_A_historical_extended_comparators"],
        "expB_scenarios": len(expB_rows) + len(subgrid_rows),
        "expC_rows": len(expC_rows),
    })
    with (output / "cut-errors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    if not midi_only:
        from coupled_midi.matrix_dashboard import write_dashboard
        from coupled_midi.phase_evidence_dashboard import add_evidence_panel
        ordered_entries = [{fk: fv for fk, fv in demos[k].items() if fk != "trial"} for k in sorted(demos)]
        ordered_reports = [(demos[k]["title"], {"trials": [demos[k]["trial"]]}) for k in sorted(demos)]
        dash = output / "dashboard.html"
        write_dashboard(dash, ordered_entries)
        add_evidence_panel(dash, ordered_entries, ordered_reports)

    print(f"Done: {len(jobs)} exact native RxInfer chains, max inhomogeneous FB error={max_err:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--write-freeze", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.freeze, args.development, args.midi_only, args.preflight, args.write_freeze)


if __name__ == "__main__":
    main()
