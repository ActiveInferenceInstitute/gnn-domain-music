"""Benchmark bar-phase disambiguation among legal quarter-phase starts."""

import argparse
from copy import deepcopy
from itertools import chain
import json
from pathlib import Path

from coupled_midi import tempo_anchor_benchmark as anchor_benchmark
from coupled_midi import tempo_return_phase_benchmark as previous
from coupled_midi.offquarter_benchmark import verify_trace
from coupled_midi.benchmark import BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE
from coupled_midi.benchmark import assert_paired, partitions, verify_mask
from coupled_midi.capped_benchmark import assert_attack_cap
from coupled_midi.refined_benchmark import PUBLISHED_COUPLED, require_fresh, verify_freeze
from coupled_midi.score_translation import add_score_trace
from coupled_midi.tempo_gate_benchmark import change_delay, measure, value, verify_note_replay
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from coupled_midi.tempo_recovery_benchmark import input_paths
from coupled_midi.tempo_return_timing_benchmark import change_timing
from real_midi.audition import Timeline, write_wav
from real_midi.engine import infer_batch, load_models
from real_midi.score import write_score
from real_midi.study import load_work, parse_seeds, pooled, save_json, sha

ARMS = ("phase", "bar")
TAKES = (*anchor_benchmark.TAKES, *ARMS)
MATRIX_ROLES = ("gate", "recovery", "anchor", *ARMS)
DEFAULT_CORPUS = BASELINE / "bar_phase_challenge"
DEFAULT_FREEZE = HERE / "bar-phase-protocol.json"


def model_paths(directory):
    return input_paths(directory) | {
        "anchor": [directory / "tempo_anchor.gnn.md"],
        "sequence": [directory / "offquarter_sequence.gnn.md", directory / "bar_phase.gnn.md"],
    }


def freeze_inputs(corpus, works, directory=HERE / "models"):
    """Return the exact code, model, provenance, and score payload to pin."""
    parent = HERE / "offquarter-protocol.json"
    inherited = json.loads(parent.read_bytes())["sha256"]
    root = HERE.parent
    return list(dict.fromkeys([
        *(root / path for path in inherited), parent, Path(__file__),
        HERE / "bar_phase.py", corpus / "provenance.json",
        corpus / "enrollment.json", corpus / "README.md",
        *(corpus / work[key] for work in works for key in ("file", "score_source_file")),
        *chain.from_iterable(model_paths(directory).values()),
    ]))


def heldout_freeze(path, corpus, works, seeds, directory=HERE / "models"):
    earlier = [
        work for name in (*previous.PREVIOUS_CORPORA, "return_phase_challenge",
                     "return_timing_development", "return_phase_development", "offquarter_challenge")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    return verify_freeze(path, freeze_inputs(corpus, works, directory), seeds)


def activation(prepared, fitted, matrices, finished):
    phase, bar = (matrices[arm] for arm in ARMS)
    if any(phase[key] != bar[key] for key in ("ticks", "state_labels", "transition")):
        raise ValueError("Bar phase changed the paired state space, pulse grid, or transition")
    before, after = (verify_trace(prepared[arm], fitted[arm], matrices[arm]) for arm in ARMS)
    left, right = (finished[arm][1] for arm in ARMS)
    uncued, stage = (prepared[arm] for arm in ARMS)
    if (uncued.candidate_starts != stage.candidate_starts or uncued.quarter_starts != stage.quarter_starts
            or list(uncued.supported_starts) != list(stage.quarter_starts)
            or not set(stage.supported_starts).issubset(stage.quarter_starts)):
        raise ValueError("The arms do not share a common quarter-phase support")
    changed = left.tempos != right.tempos
    novel = before != after
    emission_changed = phase["emission"] != bar["emission"]
    if not stage.bar_applied and (emission_changed or novel or changed):
        raise ValueError("An inactive bar constraint altered the paired output")
    if stage.bar_applied and (not emission_changed or not novel):
        raise ValueError("The registered bar-phase restriction did not change native inference")
    return {
        "phase_applied": stage.phase_applied,
        "bar_applied": stage.bar_applied,
        "candidate_starts": list(stage.candidate_starts),
        "quarter_starts": list(stage.quarter_starts),
        "supported_starts": list(stage.supported_starts),
        "novel_native_posterior": novel,
        "maximum_posterior_delta": max(
            (abs(a - b) for x, y in zip(before, after, strict=True) for a, b in zip(x, y, strict=True)),
            default=0.0,
        ),
        "changed_rendered_tempo": changed,
    }


def paired_timing(trials):
    """Apply the published paired metric to quarter-phase and bar-phase arms."""
    rows = [trial | {"metrics": {"timing": trial["metrics"]["phase"], "phase": trial["metrics"]["bar"]}}
            for trial in trials]
    result = previous.paired_timing(rows)
    renames = {key: key.replace("timing_", "phase_", 1) if key.startswith("timing_")
               else key.replace("phase_", "bar_", 1) for key in result}
    return {renames.get(key, key): value for key, value in result.items()}


def aggregate(trials):
    report = anchor_benchmark.aggregate(trials)
    for arm in ARMS:
        result = pooled(trials, arm)
        rows = [trial["metrics"][arm]["tempo"] for trial in trials]
        result["tempo"]["significant_transitions"] = {
            field: sum(row["significant_transitions"][field] for row in rows)
            for field in rows[0]["significant_transitions"]
        }
        result["tempo"]["matched_delay"] = change_timing(
            {"target_changes": list(chain.from_iterable(row["target_changes"] for row in rows))}
        )
        report[arm] = result
    return report


def demo(output, work, takes, trial, details, matrices, render_audio):
    entry = anchor_benchmark.demo(output, work, takes[:-len(ARMS)], trial, details, matrices, render_audio)
    folder = output / work["id"]
    for arm, take in zip(ARMS, takes[-len(ARMS):], strict=True):
        midi = folder / f"{arm}.mid"
        write_score(midi, take)
        timeline = Timeline.from_score(take)
        variant = {"midi": midi.relative_to(output).as_posix(),
                   "pulse_seconds": [timeline.time(tick) for tick in entry["pulse_ticks"]],
                   "duration_seconds": timeline.time(take.end)}
        facts = {"midi_sha256": sha(midi), "notes": len(take.notes),
                 "tempo_events": len(take.tempos), "meter_events": len(take.meters)}
        if render_audio:
            wave = folder / f"{arm}.wav"
            write_wav(wave, take)
            variant["audio"] = wave.relative_to(output).as_posix()
            facts["wav_sha256"] = sha(wave)
        entry["variants"][arm] = variant
        entry["assets"][arm] = facts
    baseline, conditioned = (value(trial["metrics"][arm]["tempo"]["matched_delay"]["mae_ticks"])
                             for arm in ARMS)
    entry["seed"] = trial["seed"]
    entry["summary"] = f"Mask seed {trial['seed']}. Matched cut error: quarter phase {baseline} ticks, bar phase {conditioned} ticks."
    return add_score_trace(output, work["id"], entry, work)


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only, preflight=False):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.bar_phase import finish_bar_sequence, load_bar_model, prepare_bar_sequence, read_bar_sequence
    from coupled_midi.tempo_anchor import finish_anchor, load_anchor_models, prepare_anchor
    from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate
    from coupled_midi.tempo_recovery import finish_recovery, load_recovery_models, prepare_recovery

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [work for work in provenance["works"] if only_work is None or work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    if not development and (len(seeds) < 2 or only_work is not None):
        raise ValueError("Held-out evaluation requires multiple seeds and the complete frozen corpus")
    freeze = None if development else heldout_freeze(freeze_path, corpus, works, seeds, directory)
    base_specs = load_models(BASELINE / "models")
    sequence_spec = load_bar_model(directory)
    stages = (
        ("coupled", load_coupled_models(HERE / "models"), prepare_pair, finish_pair),
        ("capped", load_capped_models(directory), prepare_capped, finish_capped),
        ("gate", load_gate_models(directory), prepare_gate, finish_gate),
        ("recovery", load_recovery_models(directory), prepare_recovery, finish_recovery),
        ("anchor", load_anchor_models(directory), prepare_anchor, finish_anchor),
    )

    output.mkdir(parents=True, exist_ok=True)
    native_counts = dict.fromkeys(("baseline", *TAKES[2:]), 0)
    runtime = None
    trials, demos = [], {}

    def fit(method, candidates):
        nonlocal runtime
        payload = list(chain.from_iterable(case.models for case in candidates))
        if not payload:
            return [[] for _ in candidates]
        result = infer_batch(payload)
        runtime = runtime or result["runtime"]
        if runtime != result["runtime"]:
            raise ValueError("Native runtime changed during the benchmark")
        native_counts[method] += len(result["results"])
        return list(partitions(candidates, result))

    designs = []
    for work in works:
        score, targets = load_work(corpus, work)
        name = work["score_source_file"]
        if name != Path(name).name or work["excerpt"][0] % score.ppq:
            raise ValueError("Sequence cue needs a registered score file and a quarter-aligned excerpt")
        cue = read_bar_sequence(corpus / name, work["score_source_sha256"], work["sequence_cue"])
        plans = [mask_plan(work, score, targets, seed) for seed in seeds]
        cases, windows = zip(*(registered_case(work, score, base_specs, plan, seed)
                               for plan, seed in zip(plans, seeds, strict=True)), strict=True)
        for case in cases:
            verify_mask(case, targets)
        prepared = {
            arm: [prepare_bar_sequence(case, cue, sequence_spec, use_bar=arm == "bar",
                                       excerpt_start_tick=work["excerpt"][0]) for case in cases]
            for arm in ARMS
        }
        if not development and any(len(stage.quarter_starts) < 2 or not stage.bar_applied
                                   for stage in prepared["bar"]):
            raise ValueError("Every held-out mask must have competing quarter starts and active bar support")
        designs.append((work, score, targets, plans, cases, windows, prepared))
    if preflight:
        save_json(output / "support.json", {
            "freeze": freeze,
            "works": {
                work["id"]: [
                    {"seed": seed, "quarter_starts": list(stage.quarter_starts),
                     "bar_starts": list(stage.supported_starts), "bar_applied": stage.bar_applied}
                    for seed, stage in zip(seeds, prepared["bar"], strict=True)
                ]
                for work, _, _, _, _, _, prepared in designs
            },
        })
        return

    for work, score, targets, plans, cases, windows, prepared in designs:
        past = [cases, fit("baseline", cases)]
        fitted = {}
        for key, specs, prepare_stage, _ in stages:
            args = past if key in ("coupled", "capped") else past[:1] + past[2:]
            prepared[key] = [prepare_stage(*trial, specs) for trial in zip(*args, strict=True)]
            fitted[key] = fit(key, prepared[key])
            past.extend((prepared[key], fitted[key]))
        for arm in ARMS:
            fitted[arm] = fit(arm, prepared[arm])

        selected_demo = None
        for i, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            finished = {key: finish_stage(prepared[key][i], fitted[key][i])
                        for key, _, _, finish_stage in stages}
            observed, _, reference = finished["coupled"]
            observed_anchor, prior_score, prior_detail = finished["anchor"]
            for arm in ARMS:
                finished[arm] = finish_bar_sequence(prepared[arm][i], fitted[arm][i],
                                                observed_anchor, prior_score, deepcopy(prior_detail))
            if any(observed != result[0] for result in finished.values()):
                raise ValueError("All stages must share the same degraded input")
            for _, _, detail in finished.values():
                assert_paired(reference, detail)
            assert_attack_cap(reference, finished["capped"][2])

            matrices = {key: finished[key][2]["matrix_trace"] for key in MATRIX_ROLES}
            details = {key: {field: val for field, val in detail.items() if field != "matrix_trace"}
                       for key, (_, _, detail) in finished.items()}
            takes = (score, observed, *(finished[key][1] for key in TAKES[2:]))
            metrics = {"observed": measure(score, observed, reference, targets, "observed")}
            for key in TAKES[2:]:
                metrics[key] = measure(score, finished[key][1], details[key], targets, "recovered")
            for key, row in metrics.items():
                summarizer = change_timing if key in ARMS else change_delay
                row["tempo"]["matched_delay"] = summarizer(row["tempo"])
            for key in MATRIX_ROLES:
                verify_note_replay(finished["capped"][1], finished[key][1], details["capped"], details[key],
                                   metrics["capped"], metrics[key])
                if details[key]["meter"] != details["capped"]["meter"]:
                    raise ValueError("Tempo sequence changed the capped meter trace")

            facts = activation({arm: prepared[arm][i] for arm in ARMS},
                               {arm: fitted[arm][i] for arm in ARMS}, matrices, finished)
            trial = {
                "work": work["id"], "seed": seed, "ppq": score.ppq,
                "source_targets": targets, "mask_centers": plan, "tempo_windows_source_ticks": windows[i],
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in details.items()},
                **{arm: details[arm]["sequence"] for arm in ARMS},
                "activation": facts, "metrics": metrics,
            }
            trials.append(trial)
            if selected_demo is None or previous.demo_priority(facts) > previous.demo_priority(selected_demo[1]["activation"]):
                selected_demo = (takes, trial, details, matrices)
        demos[work["id"]] = demo(output, work, *selected_demo, not midi_only)
        print(f"Completed {work['id']}", flush=True)

    active = [trial for trial in trials if trial["activation"]["novel_native_posterior"]]
    report = {
        "schema": "gnn-domain-music/bar-phase-sequence-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": {key: {path.name: sha(path) for path in models}
                        for key, models in model_paths(directory).items()},
        "native_cases": native_counts, "trials": trials, "demos": demos,
        "capped_note_replay_verified": True, "capped_meter_replay_verified": True,
        "activation": {
            "native_changed_trials": len(active), "total_trials": len(trials),
            "bar_applied_trials": sum(row["activation"]["bar_applied"] for row in trials),
            "rendered_tempo_changed_trials": sum(row["activation"]["changed_rendered_tempo"] for row in trials),
            "affected_works": sorted({row["work"] for row in active}),
            "active_summary": aggregate(active) if active else None,
        },
        "summary": aggregate(trials),
        "paired_timing": paired_timing(trials),
        "per_work": {work["id"]: aggregate([row for row in trials if row["work"] == work["id"]])
                     for work in works},
        "scoring": {
            "protocol": "Arms share MIDI masks, ordered score rates, dwell durations, quarter-phase support and capped notes and meter. "
                        "The bar arm further restricts those same-phase starts with the source-derived position modulo the bar duration.",
            "tempo": "The cut match requires the correct adjacent rates within one quarter. "
                     "Signed and absolute delays use matched cuts. Exact fractions use all masked targets.",
            "pooling": "Micro averages across repeated, paired masks of fixed excerpts. The work-level results retain those groups.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        from coupled_midi.matrix_dashboard import write_dashboard
        write_dashboard(output / "listen.html", list(demos.values()))
    print(f"{len(trials)} paired trials; {sum(native_counts.values())} native chains: {native_counts}")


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
    parser.add_argument("--preflight", action="store_true",
                        help="Validate every registered support set without running native inference")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only, args.preflight)


if __name__ == "__main__":
    main()
