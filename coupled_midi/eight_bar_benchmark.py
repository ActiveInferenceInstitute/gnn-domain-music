"""Benchmark eight-bar disambiguation among legal four-bar starts."""

import argparse
from copy import deepcopy
from itertools import chain
import json
import os
from pathlib import Path
from statistics import mean
import subprocess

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
from run import PROJECT

ARMS = ("four_bar", "eight_bar")
TAKES = (*anchor_benchmark.TAKES, *ARMS)
MATRIX_ROLES = ("gate", "recovery", "anchor", *ARMS)
DEFAULT_CORPUS = BASELINE / "eight_bar_challenge"
DEFAULT_FREEZE = HERE / "eight-bar-protocol.json"
EXACT_WORKER = HERE / "eight_bar_infer.jl"


def model_paths(directory):
    return input_paths(directory) | {
        "anchor": [directory / "tempo_anchor.gnn.md"],
        "sequence": [directory / "offquarter_sequence.gnn.md", directory / "bar_phase.gnn.md",
                     directory / "score_cycle.gnn.md", directory / "four_bar.gnn.md",
                     directory / "eight_bar.gnn.md"],
    }


def freeze_inputs(corpus, works, directory=HERE / "models"):
    """Return the exact code, model, provenance, and score payload to pin."""
    parent = HERE / "four-bar-protocol.json"
    inherited = json.loads(parent.read_bytes())["sha256"]
    root = HERE.parent
    return list(dict.fromkeys([
        *(root / path for path in inherited), parent, Path(__file__),
        HERE / "eight_bar.py", HERE / "eight_bar_source.py", EXACT_WORKER,
        PROJECT / "Project.toml", PROJECT / "Manifest.toml", corpus / "provenance.json",
        corpus / "enrollment.json", corpus / "README.md",
        *(corpus / work[key] for work in works for key in ("file", "score_source_file")),
        *chain.from_iterable(model_paths(directory).values()),
    ]))


def heldout_freeze(path, corpus, works, seeds, directory=HERE / "models"):
    earlier = [
        work for name in (*previous.PREVIOUS_CORPORA, "return_phase_challenge",
                     "return_timing_development", "return_phase_development", "offquarter_challenge",
                     "bar_phase_challenge", "score_cycle_challenge", "four_bar_challenge")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    return verify_freeze(path, freeze_inputs(corpus, works, directory), seeds)


def has_four_bar_competitors(stage, pulse_steps):
    """A retained onset must have a rejected neighbor exactly four bars away."""
    distance = stage.eight_bar_period * pulse_steps / 2
    rejected = set(stage.four_bar_starts) - set(stage.supported_starts)
    return stage.eight_bar_applied and len(stage.supported_starts) == 1 and any(
        start - distance in rejected or start + distance in rejected
        for start in stage.supported_starts
    )


def activation(prepared, fitted, matrices, finished):
    four_bar, eight_bar = (matrices[arm] for arm in ARMS)
    if any(four_bar[key] != eight_bar[key] for key in ("ticks", "state_labels", "transition")):
        raise ValueError("Eight-bar support changed the paired state space, pulse grid, or transition")
    before, after = (verify_trace(prepared[arm], fitted[arm], matrices[arm]) for arm in ARMS)
    left, right = (finished[arm][1] for arm in ARMS)
    uncued, stage = (prepared[arm] for arm in ARMS)
    if (uncued.candidate_starts != stage.candidate_starts or uncued.quarter_starts != stage.quarter_starts
            or uncued.bar_starts != stage.bar_starts
            or uncued.cycle_starts != stage.cycle_starts
            or uncued.four_bar_starts != stage.four_bar_starts
            or list(uncued.supported_starts) != list(stage.four_bar_starts)
            or not set(stage.supported_starts).issubset(stage.four_bar_starts)):
        raise ValueError("The arms do not share a common four-bar support")
    changed = left.tempos != right.tempos
    novel = before != after
    emission_changed = four_bar["emission"] != eight_bar["emission"]
    rejected = set(stage.four_bar_starts) - set(stage.supported_starts)
    for t, (before_row, after_row) in enumerate(zip(uncued.packet["likelihoods"], stage.packet["likelihoods"], strict=True)):
        expected = before_row.copy()
        if t in rejected:
            expected[stage.cut_states[0] + 1] = 0.0
        if expected != after_row:
            raise ValueError("Unexpected change outside rejected first-entry likelihoods")
    if uncued.packet["prior"] != stage.packet["prior"]:
        raise ValueError("The arms must share a native prior")
    if not stage.eight_bar_applied and (emission_changed or novel or changed):
        raise ValueError("An inactive eight-bar constraint altered the paired output")
    if stage.eight_bar_applied and (not emission_changed or not novel):
        raise ValueError("The registered eight-bar restriction did not change native inference")
    return {
        "phase_applied": stage.phase_applied,
        "bar_applied": stage.bar_applied,
        "cycle_applied": stage.cycle_applied,
        "four_bar_applied": stage.four_bar_applied,
        "eight_bar_applied": stage.eight_bar_applied,
        "candidate_starts": list(stage.candidate_starts),
        "quarter_starts": list(stage.quarter_starts),
        "bar_starts": list(stage.bar_starts),
        "cycle_starts": list(stage.cycle_starts),
        "four_bar_starts": list(stage.four_bar_starts),
        "supported_starts": list(stage.supported_starts),
        "novel_native_posterior": novel,
        "maximum_posterior_delta": max(
            (abs(a - b) for x, y in zip(before, after, strict=True) for a, b in zip(x, y, strict=True)),
            default=0.0,
        ),
        "changed_rendered_tempo": changed,
    }


def paired_timing(trials):
    """Apply the published paired metric to four-bar and eight-bar arms."""
    rows = [trial | {"metrics": {"timing": trial["metrics"]["four_bar"], "phase": trial["metrics"]["eight_bar"]}}
            for trial in trials]
    result = previous.paired_timing(rows)
    renames = {key: key.replace("timing_", "four_bar_", 1) if key.startswith("timing_")
               else key.replace("phase_", "eight_bar_", 1) for key in result}
    return {renames.get(key, key): value for key, value in result.items()}


def ordinal_cuts(targets, by_arm):
    """Score each registered sequence cut even when it misses the event tolerance."""
    return [
        {
            "reference_tick": target, "four_bar_tick": four_bar_tick, "eight_bar_tick": eight_bar_tick,
            "four_bar_error_ticks": four_bar_tick - target, "eight_bar_error_ticks": eight_bar_tick - target,
        }
        for target, four_bar_tick, eight_bar_tick in
        zip(targets["tempo"], *(by_arm[arm]["cut_ticks"] for arm in ARMS), strict=True)
    ]


def ordinal_timing(trials):
    """Aggregate all ordered cut errors, separate from tolerance-matched metrics."""
    normalized = {
        arm: [cut[f"{arm}_error_ticks"] / trial["ppq"] for trial in trials
              for cut in trial["ordinal_cuts"]]
        for arm in ARMS
    }
    pairs = list(zip(*(normalized[arm] for arm in ARMS), strict=True))
    return {
        "targets": len(pairs),
        "four_bar_mae_quarters": mean(abs(old) for old, _ in pairs),
        "eight_bar_mae_quarters": mean(abs(new) for _, new in pairs),
        "four_bar_exact_targets": sum(old == 0 for old, _ in pairs),
        "eight_bar_exact_targets": sum(new == 0 for _, new in pairs),
        "improved_targets": sum(abs(new) < abs(old) for old, new in pairs),
        "worsened_targets": sum(abs(new) > abs(old) for old, new in pairs),
    }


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
    baseline, conditioned = (value(mean(abs(cut[f"{arm}_error_ticks"]) for cut in trial["ordinal_cuts"]))
                             for arm in ARMS)
    entry["seed"] = trial["seed"]
    entry["summary"] = f"Mask seed {trial['seed']}. Ordered cut error: four-bar {baseline} ticks, eight-bar {conditioned} ticks."
    return add_score_trace(output, work["id"], entry, work)


def infer_exact_sequence(models):
    result = subprocess.run(
        [os.environ.get("JULIA", "julia"), "--startup-file=no", f"--project={PROJECT}", str(EXACT_WORKER)],
        input=json.dumps({"models": models}, allow_nan=False), text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(result.stdout)


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only, preflight=False):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.eight_bar import (
        finish_eight_bar_sequence, load_eight_bar_model, prepare_eight_bar_sequence, read_eight_bar_sequence,
    )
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
    sequence_spec = load_eight_bar_model(directory)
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

    def fit(method, candidates, infer=infer_batch):
        nonlocal runtime
        payload = list(chain.from_iterable(case.models for case in candidates))
        if not payload:
            return [[] for _ in candidates]
        result = infer(payload)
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
        cue = read_eight_bar_sequence(corpus / name, work["score_source_sha256"], work["sequence_cue"])
        plans = [mask_plan(work, score, targets, seed) for seed in seeds]
        cases, windows = zip(*(registered_case(work, score, base_specs, plan, seed)
                               for plan, seed in zip(plans, seeds, strict=True)), strict=True)
        for case in cases:
            verify_mask(case, targets)
        prepared = {
            arm: [prepare_eight_bar_sequence(case, cue, sequence_spec, use_eight_bar=arm == "eight_bar",
                                       excerpt_start_tick=work["excerpt"][0]) for case in cases]
            for arm in ARMS
        }
        if not development and any(not has_four_bar_competitors(stage, case.pulse.steps)
                                   for stage, case in zip(prepared["eight_bar"], cases, strict=True)):
            raise ValueError("Every held-out mask must resolve a competing start exactly four bars away")
        designs.append((work, score, targets, plans, cases, windows, prepared))
    if preflight:
        save_json(output / "support.json", {
            "freeze": freeze,
            "works": {
                work["id"]: [
                    {"seed": seed, "quarter_starts": list(stage.quarter_starts),
                     "bar_starts": list(stage.bar_starts), "cycle_starts": list(stage.cycle_starts),
                     "four_bar_starts": list(stage.four_bar_starts),
                     "eight_bar_starts": list(stage.supported_starts), "eight_bar_applied": stage.eight_bar_applied}
                    for seed, stage in zip(seeds, prepared["eight_bar"], strict=True)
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
        both_arms = [case for arm in ARMS for case in prepared[arm]]
        native_results = fit("four_bar", both_arms, infer_exact_sequence)
        native_counts["eight_bar"] += len(cases)
        native_counts["four_bar"] -= len(cases)
        for arm, offset in zip(ARMS, (0, len(cases)), strict=True):
            fitted[arm] = native_results[offset:offset + len(cases)]

        selected_demo = None
        for i, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            finished = {key: finish_stage(prepared[key][i], fitted[key][i])
                        for key, _, _, finish_stage in stages}
            observed, _, reference = finished["coupled"]
            observed_anchor, prior_score, prior_detail = finished["anchor"]
            for arm in ARMS:
                finished[arm] = finish_eight_bar_sequence(prepared[arm][i], fitted[arm][i],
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
            by_arm = {arm: details[arm]["sequence"] for arm in ARMS}
            trial = {
                "work": work["id"], "seed": seed, "ppq": score.ppq,
                "source_targets": targets, "mask_centers": plan, "tempo_windows_source_ticks": windows[i],
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in details.items()},
                **by_arm,
                "ordinal_cuts": ordinal_cuts(targets, by_arm),
                "activation": facts, "metrics": metrics,
            }
            trials.append(trial)
            if selected_demo is None or previous.demo_priority(facts) > previous.demo_priority(selected_demo[1]["activation"]):
                selected_demo = (takes, trial, details, matrices)
        demos[work["id"]] = demo(output, work, *selected_demo, not midi_only)
        print(f"Completed {work['id']}", flush=True)

    active = [trial for trial in trials if trial["activation"]["novel_native_posterior"]]
    report = {
        "schema": "gnn-domain-music/eight-bar-sequence-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "sequence_backend": "RxInfer known matrix transitions and categorical products preserving structural zeros",
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": {key: {path.name: sha(path) for path in models}
                        for key, models in model_paths(directory).items()},
        "native_cases": native_counts, "trials": trials, "demos": demos,
        "capped_note_replay_verified": True, "capped_meter_replay_verified": True,
        "activation": {
            "native_changed_trials": len(active), "total_trials": len(trials),
            "eight_bar_applied_trials": sum(row["activation"]["eight_bar_applied"] for row in trials),
            "rendered_tempo_changed_trials": sum(row["activation"]["changed_rendered_tempo"] for row in trials),
            "affected_works": sorted({row["work"] for row in active}),
            "active_summary": aggregate(active) if active else None,
        },
        "summary": aggregate(trials),
        "paired_timing": paired_timing(trials),
        "ordinal_timing": ordinal_timing(trials),
        "per_work": {work["id"]: aggregate([row for row in trials if row["work"] == work["id"]])
                     for work in works},
        "scoring": {
            "protocol": "Arms share MIDI masks, ordered score rates, dwell durations, four-bar support and capped notes and meter. "
                        "The eight-bar arm further restricts same-four-bar-phase starts using the source position modulo eight bars.",
            "tempo": "The cut match requires the correct adjacent rates within one quarter. "
                     "Matched metrics use that tolerance. Ordinal timing compares the registered ordered "
                     "sequence cuts without a tolerance and expresses all-target MAE in quarters.",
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
