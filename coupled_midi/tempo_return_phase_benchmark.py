"""Benchmark publisher quarter-phase cues on matched MIDI masks."""
import argparse
from itertools import chain
import json
from pathlib import Path
from statistics import mean

from coupled_midi import tempo_return_benchmark as return_benchmark
from coupled_midi import tempo_return_timing_benchmark as previous
from coupled_midi.benchmark import BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE, assert_paired, partitions, verify_mask
from coupled_midi.capped_benchmark import assert_attack_cap
from coupled_midi.refined_benchmark import PUBLISHED_COUPLED, require_fresh, verify_freeze
from coupled_midi.tempo_gate_benchmark import change_delay, measure, value, verify_note_replay
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from real_midi.audition import Timeline, write_wav
from real_midi.engine import infer_batch, load_models
from real_midi.score import write_score
from real_midi.study import load_work, parse_seeds, pooled, save_json, sha

TAKES = (*previous.TAKES, "phase")
MATRIX_ROLES = (*previous.MATRIX_ROLES, "phase")
PREVIOUS_CORPORA = (*previous.PREVIOUS_CORPORA, "return_timing_challenge")


def model_paths(directory):
    return previous.model_paths(directory) | {"phase": [directory / "tempo_return_phase.gnn.md"]}


def freeze_inputs(model_paths, corpus, works):
    previous_freeze = HERE / "tempo-return-timing-protocol.json"
    shared = json.loads(previous_freeze.read_bytes())["sha256"]
    root = HERE.parent
    return list(dict.fromkeys([
        *(root / path for path in shared if not path.startswith("real_midi/return_timing_challenge/")),
        previous_freeze, Path(__file__), HERE / "tempo_return_phase.py",
        corpus / "provenance.json",
        *(corpus / row[key] for row in works for key in ("file", "score_source_file")),
        *chain.from_iterable(model_paths.values()),
    ]))


def heldout_freeze(path, model_paths, corpus, works, seeds):
    earlier = [
        work for name in PREVIOUS_CORPORA
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    return verify_freeze(path, freeze_inputs(model_paths, corpus, works), seeds)


def paired_timing(trials):
    """Compare the exact same target cuts, including unmatched counts in the denominator."""
    pairs = []
    targets = 0
    for trial in trials:
        before, after = (trial["metrics"][key]["tempo"]["target_changes"] for key in ("timing", "phase"))
        for old, new in zip(before, after, strict=True):
            if (old["reference_tick"], old["masked_at_change"]) != (new["reference_tick"], new["masked_at_change"]):
                raise ValueError("Timing evaluation changed the registered tempo targets")
            if old["masked_at_change"]:
                targets += 1
                if old["error_ticks"] is not None and new["error_ticks"] is not None:
                    pairs.append((old["error_ticks"], new["error_ticks"]))
    return {
        "masked_targets": targets,
        "common_matched_targets": len(pairs),
        "timing_mae_ticks": mean(abs(old) for old, _ in pairs) if pairs else None,
        "phase_mae_ticks": mean(abs(new) for _, new in pairs) if pairs else None,
        "timing_exact_targets": sum(old == 0 for old, _ in pairs),
        "phase_exact_targets": sum(new == 0 for _, new in pairs),
        "improved_targets": sum(abs(new) < abs(old) for old, new in pairs),
        "worsened_targets": sum(abs(new) > abs(old) for old, new in pairs),
    }


def aggregate(trials):
    summary = previous.aggregate(trials)
    item = pooled(trials, "phase")
    rows = [trial["metrics"]["phase"]["tempo"] for trial in trials]
    item["tempo"]["significant_transitions"] = {
        field: sum(row["significant_transitions"][field] for row in rows)
        for field in rows[0]["significant_transitions"]
    }
    item["tempo"]["matched_delay"] = previous.change_timing({
        "target_changes": list(chain.from_iterable(row["target_changes"] for row in rows)),
    })
    return summary | {"phase": item}


def demo(output, work, takes, trial, details, matrices, render_audio):
    before_trial = trial | {"activation": trial["timing_activation"]}
    asset = previous.demo(output, work, takes[:-1], before_trial, details, matrices, render_audio)
    score = takes[-1]
    folder = output / work["id"]
    midi = folder / "phase.mid"
    write_score(midi, score)
    timeline = Timeline.from_score(score)
    variant = {
        "midi": midi.relative_to(output).as_posix(),
        "pulse_seconds": [timeline.time(tick) for tick in asset["pulse_ticks"]],
        "duration_seconds": timeline.time(score.end),
    }
    facts = {"midi_sha256": sha(midi), "notes": len(score.notes),
             "tempo_events": len(score.tempos), "meter_events": len(score.meters)}
    if not trial["activation"]["novel_native_posterior"]:
        if facts["midi_sha256"] != asset["assets"]["timing"]["midi_sha256"]:
            raise ValueError("Inactive phase changed editable MIDI bytes")
        if asset["matrix_variant_sha256"]["phase"] != asset["matrix_variant_sha256"]["timing"]:
            raise ValueError("Inactive phase changed matrix trace bytes")
    if render_audio:
        wave = folder / "phase.wav"
        write_wav(wave, score)
        variant["audio"] = wave.relative_to(output).as_posix()
        facts["wav_sha256"] = sha(wave)
    asset["variants"]["phase"] = variant
    asset["assets"]["phase"] = facts
    base, improved = (value(trial["metrics"][key]["tempo"]["matched_delay"]["mae_ticks"])
                      for key in ("timing", "phase"))
    asset["summary"] = f'Mask seed {trial["seed"]}. Matched-cut MAE: timing {base} ticks, score phase {improved} ticks.'
    save_json(folder / "trace.json", {"trial": trial, **details})
    return asset


def demo_priority(facts):
    return facts["changed_rendered_tempo"], facts["novel_native_posterior"]


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.tempo_anchor import finish_anchor, load_anchor_models, prepare_anchor
    from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate
    from coupled_midi.tempo_plateau import finish_plateau, load_plateau_models, prepare_plateau, read_score_rates
    from coupled_midi.tempo_recovery import finish_recovery, load_recovery_models, prepare_recovery
    from coupled_midi.tempo_return import finish_return, load_return_models, prepare_return
    from coupled_midi.tempo_return_phase import finish_phase, load_phase_models, prepare_phase, read_phase_cues
    from coupled_midi.tempo_return_timing import finish_timing, load_timing_models, prepare_timing, read_timing_cues

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [row for row in provenance["works"] if only_work is None or row["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    if not development and (len(seeds) < 2 or only_work is not None):
        raise ValueError("Held-out evaluation requires multiple seeds and the complete frozen corpus")
    paths = model_paths(directory)
    freeze = None if development else heldout_freeze(freeze_path, paths, corpus, works, seeds)

    base_specs = load_models(BASELINE / "models")
    plateau_specs = load_plateau_models(directory)
    return_specs = load_return_models(directory)
    timing_specs = load_timing_models(directory)
    phase_specs = load_phase_models(directory)
    stages = (
        ("coupled", load_coupled_models(HERE / "models"), prepare_pair, finish_pair),
        ("capped", load_capped_models(directory), prepare_capped, finish_capped),
        ("gate", load_gate_models(directory), prepare_gate, finish_gate),
        ("recovery", load_recovery_models(directory), prepare_recovery, finish_recovery),
        ("anchor", load_anchor_models(directory), prepare_anchor, finish_anchor),
    )
    output.mkdir(parents=True, exist_ok=True)
    runtime = None
    native_counts = dict.fromkeys(("baseline", *TAKES[2:]), 0)
    trials, demos = [], {}

    def fit(method, candidates):
        nonlocal runtime
        payload = list(chain.from_iterable(case.models for case in candidates))
        if not payload:
            return [[] for _ in candidates]
        native = infer_batch(payload)
        runtime = runtime or native["runtime"]
        if runtime != native["runtime"]:
            raise ValueError("Native runtime changed during the benchmark")
        native_counts[method] += len(native["results"])
        return list(partitions(candidates, native))

    for work in works:
        score, targets = load_work(corpus, work)
        name = work["score_source_file"]
        if name != Path(name).name:
            raise ValueError("Score source must be a file in the registered corpus")
        score_rates = read_score_rates(corpus / name, work["score_source_sha256"])
        timing_cues = read_timing_cues(corpus / name, work["score_source_sha256"], work.get("score_timing_cues", []))
        phase_cues = read_phase_cues(corpus / name, work["score_source_sha256"], timing_cues,
                                     work.get("score_phase_cues", []))
        if (timing_cues or phase_cues) and work["excerpt"][0] % score.ppq:
            raise ValueError("Untimed publisher cues require a quarter-aligned excerpt origin")
        plans = [mask_plan(work, score, targets, seed) for seed in seeds]
        cases, windows = zip(*(registered_case(work, score, base_specs, plan, seed)
                               for seed, plan in zip(seeds, plans, strict=True)), strict=True)
        for case in cases:
            verify_mask(case, targets)
        past = [cases, fit("baseline", cases)]
        prepared, fitted = {}, {}
        for key, specs, prepare_stage, _ in stages:
            args = past if key in ("coupled", "capped") else past[:1] + past[2:]
            prepared[key] = [prepare_stage(*trial, specs) for trial in zip(*args, strict=True)]
            fitted[key] = fit(key, prepared[key])
            past.extend((prepared[key], fitted[key]))
        prepared["plateau"] = [
            prepare_plateau(case, anchor, fit_anchor, score_rates, plateau_specs)
            for case, anchor, fit_anchor in zip(cases, prepared["anchor"], fitted["anchor"], strict=True)
        ]
        fitted["plateau"] = fit("plateau", prepared["plateau"])
        prepared["return"] = [
            prepare_return(case, plateau, fit_plateau, score_rates, return_specs)
            for case, plateau, fit_plateau in zip(cases, prepared["plateau"], fitted["plateau"], strict=True)
        ]
        fitted["return"] = fit("return", prepared["return"])
        prepared["timing"] = [
            prepare_timing(case, prior, fit_prior, timing_cues, timing_specs)
            for case, prior, fit_prior in zip(cases, prepared["return"], fitted["return"], strict=True)
        ]
        fitted["timing"] = fit("timing", prepared["timing"])
        prepared["phase"] = [
            prepare_phase(case, prior, fit_prior, phase_cues, phase_specs)
            for case, prior, fit_prior in zip(cases, prepared["timing"], fitted["timing"], strict=True)
        ]
        fitted["phase"] = fit("phase", prepared["phase"])
        finishes = [(key, finish) for key, _, _, finish in stages] + [
            ("plateau", finish_plateau), ("return", finish_return), ("timing", finish_timing), ("phase", finish_phase),
        ]
        selected_demo = None

        for i, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            results = {key: finish(prepared[key][i], fitted[key][i]) for key, finish in finishes}
            observed, _, reference = results["coupled"]
            if any(observed != result[0] for result in results.values()):
                raise ValueError("All stages must share the same degraded input")
            for _, _, detail in results.values():
                assert_paired(reference, detail)
            assert_attack_cap(reference, results["capped"][2])
            matrices = {key: results[key][2]["matrix_trace"] for key in MATRIX_ROLES}
            details = {key: {field: val for field, val in detail.items() if field != "matrix_trace"}
                       for key, (_, _, detail) in results.items()}
            takes = (score, observed, *(results[key][1] for key in TAKES[2:]))
            metrics = {"observed": measure(score, observed, reference, targets, "observed")}
            for key in TAKES[2:]:
                metrics[key] = measure(score, results[key][1], details[key], targets, "recovered")
            for key, row in metrics.items():
                row["tempo"]["matched_delay"] = (
                    previous.change_timing(row["tempo"]) if key in ("timing", "phase") else change_delay(row["tempo"])
                )
            for key in MATRIX_ROLES:
                verify_note_replay(results["capped"][1], results[key][1], details["capped"], details[key],
                                   metrics["capped"], metrics[key])
                if details[key]["meter"] != details["capped"]["meter"]:
                    raise ValueError("Tempo recovery changed the capped meter trace")
            return_facts = return_benchmark.activation(prepared["return"][i], fitted["return"][i], matrices["plateau"],
                                               matrices["return"], results["plateau"][1], results["return"][1])
            timing_facts = return_benchmark.activation(prepared["timing"][i], fitted["timing"][i], matrices["return"],
                                        matrices["timing"], results["return"][1], results["timing"][1])
            if timing_facts["novel_native_posterior"] and not return_facts["novel_native_posterior"]:
                raise ValueError("Timing graph replaced an inactive return result")
            facts = return_benchmark.activation(prepared["phase"][i], fitted["phase"][i], matrices["timing"],
                                                matrices["phase"], results["timing"][1], results["phase"][1])
            if facts["novel_native_posterior"] and not timing_facts["novel_native_posterior"]:
                raise ValueError("Score-phase graph replaced an inactive timing result")
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "tempo_windows_source_ticks": windows[i],
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in details.items()},
                "plateau": details["plateau"].get("plateau"), "return": details["return"]["return"],
                "timing": details["timing"]["timing"], "return_activation": return_facts,
                "phase": details["phase"]["phase"], "timing_activation": timing_facts,
                "activation": facts, "metrics": metrics,
            }
            trials.append(trial)
            if selected_demo is None or demo_priority(facts) > demo_priority(selected_demo[1]["activation"]):
                selected_demo = (takes, trial, details, matrices)
        demos[work["id"]] = demo(output, work, *selected_demo, not midi_only)
        print(f"Completed {work['id']}", flush=True)

    active = [trial for trial in trials if trial["activation"]["novel_native_posterior"]]
    report = {
        "schema": "gnn-domain-music/tempo-return-phase-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE,
        "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": {key: {path.name: sha(path) for path in models} for key, models in paths.items()},
        "native_cases": native_counts, "trials": trials, "demos": demos,
        "capped_note_replay_verified": True, "capped_meter_replay_verified": True,
        "activation": {
            "native_changed_trials": len(active), "total_trials": len(trials),
            "rendered_tempo_changed_trials": sum(row["activation"]["changed_rendered_tempo"] for row in trials),
            "affected_works": sorted({row["work"] for row in active}),
            "active_summary": aggregate(active) if active else None,
        },
        "summary": aggregate(trials),
        "paired_timing": paired_timing(trials),
        "per_work": {work["id"]: aggregate([row for row in trials if row["work"] == work["id"]])
                     for work in works},
        "scoring": {
            "protocol": "Every stage shares the same MIDI mask. Plateau and return receive the ordered publisher playback rates. Timing receives the excursion duration. The score-phase model additionally receives the publisher quarter phase, without cut locations.",
            "tempo": "Masked BPM MAE. The clock recovery match requires the correct pair of adjacent rates within one quarter of a source change.",
            "pooling": "Micro-aggregated across repeated masks of fixed public-domain excerpts.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        from coupled_midi.matrix_dashboard import write_dashboard
        write_dashboard(output / "listen.html", list(demos.values()))
    if not development and not active:
        raise ValueError("Held-out did not exercise a distinct native score-phase posterior")
    print(f"{len(trials)} paired trials; {sum(native_counts.values())} native chains: {native_counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=BASELINE / "return_phase_challenge")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=HERE / "tempo-return-phase-protocol.json")
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
