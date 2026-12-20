"""Challenge tempo recovery with suppressed cues while retaining capped notes."""
import argparse
from itertools import chain
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE
from coupled_midi.benchmark import assert_paired, mask_centers, partitions, tempo_false_transitions, verify_mask
from coupled_midi.capped_benchmark import assert_attack_cap, model_inputs
from coupled_midi.refined_benchmark import PUBLISHED_COUPLED, require_fresh, verify_freeze
from real_midi.audition import Timeline, write_wav
from real_midi.engine import infer_batch, load_models, prepare
from real_midi.score import write_score
from real_midi.study import load_work, metrics, onset_timing, parse_seeds, pooled, save_json, sha

ROOT = HERE.parent
TAKES = ("original", "observed", "coupled", "capped", "gate", "recovery")
METHODS = TAKES[1:]
NATIVE_METHODS = ("baseline", "coupled", "capped", "gate", "recovery")


def input_paths(directory):
    earlier = model_inputs(directory)
    return {
        "baseline": earlier["baseline"], "coupled": earlier["coupled"],
        "capped": earlier["refined"], "gate": [directory / "tempo_gate.gnn.md"],
        "recovery": [directory / "tempo_recovery.gnn.md"],
    }


def recovery_freeze(path, model_paths, corpus, works, seeds):
    earlier = [
        work for name in ("corpus", "heldout", "fresh", "reserve", "audit", "tempo_holdout")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    required = [
        ROOT / name for name in (
            "coupled_midi/tempo_recovery.py", "coupled_midi/tempo_gate.py",
            "coupled_midi/tempo_gate_benchmark.py", "coupled_midi/capped.py", "coupled_midi/capped_benchmark.py",
            "coupled_midi/refined_benchmark.py", "coupled_midi/benchmark.py", "coupled_midi/model.py",
            "coupled_midi/guarded.py", "coupled_midi/refined.py", "coupled_midi/refined_tempo.py",
            "real_midi/engine.py", "real_midi/study.py", "real_midi/score.py", "playback/run.py",
            "playback/infer.jl",
        )
    ]
    required.extend((Path(__file__), corpus / "provenance.json"))
    required.extend(corpus / work["file"] for work in works)
    required.extend(chain.from_iterable(model_paths.values()))
    return verify_freeze(path, required, seeds)


def measure(score, take, detail, targets, mode):
    output = metrics(detail, targets, score.ppq)[mode]
    output["onset_timing"] = onset_timing(score, take, detail["note"])
    output["tempo"]["significant_transitions"] = tempo_false_transitions(detail["tempo"], mode, score.ppq)
    return output


def change_delay(tempo):
    """Calculate error on matched masked targets without dropping unmatched counts."""
    errors = [row["error_ticks"] for row in tempo["target_changes"]
              if row["masked_at_change"] and row["error_ticks"] is not None]
    return {
        "matched_targets": len(errors),
        "mean_signed_ticks": mean(errors) if errors else None,
        "mae_ticks": mean(map(abs, errors)) if errors else None,
    }


def aggregate(trials):
    out = {}
    for key in METHODS:
        row = pooled(trials, key)
        tempo = [trial["metrics"][key]["tempo"] for trial in trials]
        row["tempo"]["significant_transitions"] = {
            field: sum(t["significant_transitions"][field] for t in tempo)
            for field in tempo[0]["significant_transitions"]
        }
        row["tempo"]["matched_delay"] = change_delay({
            "target_changes": list(chain.from_iterable(t["target_changes"] for t in tempo)),
        })
        out[key] = row
    return out


def verify_note_replay(capped, gated, capped_detail, gate_detail, capped_metrics, gate_metrics):
    if capped.notes != gated.notes:
        raise ValueError("Tempo gate changed the capped MIDI note events")
    if capped.meters != gated.meters:
        raise ValueError("Tempo gate changed the capped meter events")
    if capped_detail["note"] != gate_detail["note"]:
        raise ValueError("Tempo gate changed the capped rendered note grid")
    if any(capped_metrics[key] != gate_metrics[key] for key in ("notes", "onset_timing")):
        raise ValueError("Tempo gate changed the capped note metrics")


def value(number):
    return "n/a" if number is None else f"{number:.2f}"



def interleave_posterior(trace):
    return [[prob for rate in zip(*frame, strict=True) for prob in rate]
            for frame in trace["posterior"]]


def posterior_delta(previous, current):
    return max(abs(old - new)
               for old_row, new_row in zip(previous, current, strict=True)
               for old, new in zip(old_row, new_row, strict=True))


def changed_rows(previous, current):
    return [i for i, (a, b) in enumerate(zip(
        previous["likelihoods"], current["likelihoods"], strict=True,
    )) if a != b]


def activation_facts(capped_model, capped_posterior, gate_case, gate_fit, gate_matrix,
                     recovery_case, recovery_fit, recovery_detail, recovery_matrix):
    """Separate the earlier meter gate's activation from novel edge censoring."""
    evidence = recovery_detail["recovery"]
    suppressed = sorted(evidence["suppressed_reentry_frames"])
    terminal = sorted(set(evidence["terminal_reentry_frames"]) | set(evidence.get("terminal_downweighted_frames", [])))
    if suppressed != sorted(gate_case.witnessed - gate_case.applied):
        raise ValueError("Recovery and meter gate disagree on structurally suppressed re-entry cues")
    for case, fit in ((gate_case, gate_fit), (recovery_case, recovery_fit)):
        if len(case.models) != len(fit) or len(fit) > 1:
            raise ValueError("Each tempo stage may run at most one matching native graph")
    old_posterior = interleave_posterior(gate_matrix)
    new_posterior = interleave_posterior(recovery_matrix)
    previous_native = gate_fit[0] if gate_fit else gate_case.reused
    if previous_native is None or old_posterior != previous_native["posterior"]:
        raise ValueError("Gate matrix must expose the exact native posterior")
    if recovery_fit and new_posterior != recovery_fit[0]["posterior"]:
        raise ValueError("Recovery matrix must expose the exact native posterior")
    changed_gate = changed_rows(capped_model, gate_case.tempo)
    changed_recovery = changed_rows(gate_case.tempo, recovery_case.tempo)
    gate_effect_frames = sorted(set(suppressed).intersection(changed_gate))
    recovery_effect_frames = sorted(set(terminal).intersection(changed_recovery))
    delta_old_gate = posterior_delta(capped_posterior, old_posterior)
    delta_capped = posterior_delta(capped_posterior, new_posterior)
    delta_gate = posterior_delta(old_posterior, new_posterior)
    return {
        "active": bool(gate_effect_frames and delta_old_gate > 1e-8),
        "novel_to_gate": bool(recovery_effect_frames and delta_gate > 1e-8),
        "structurally_suppressed_frames": suppressed, "terminal_reentry_frames": terminal,
        "gate_likelihood_rows_changed_vs_capped": changed_gate,
        "recovery_likelihood_rows_changed_vs_gate": changed_recovery,
        "suppressed_frames_in_gate_packet": gate_effect_frames,
        "terminal_frames_in_recovery_packet": recovery_effect_frames,
        "gate_native_tempo_graphs": len(gate_fit), "recovery_native_tempo_graphs": len(recovery_fit),
        "maximum_gate_posterior_delta_vs_capped": delta_old_gate,
        "maximum_recovery_posterior_delta_vs_capped": delta_capped,
        "maximum_recovery_posterior_delta_vs_gate": delta_gate,
        "gate_native_source": gate_case.source, "recovery_native_source": evidence.get("tempo_source"),
    }


def demo(output, work, takes, trial, traces, matrix_trace, previous_matrix, render_audio):
    folder = output / work["id"]
    folder.mkdir(parents=True, exist_ok=True)
    ticks = matrix_trace["ticks"]
    variants, assets = {}, {}
    for key, take in zip(TAKES, takes, strict=True):
        midi = folder / f"{key}.mid"
        write_score(midi, take)
        timeline = Timeline.from_score(take)
        variants[key] = {
            "midi": midi.relative_to(output).as_posix(),
            "pulse_seconds": [timeline.time(tick) for tick in ticks],
            "duration_seconds": timeline.time(take.end),
        }
        assets[key] = {
            "midi_sha256": sha(midi), "notes": len(take.notes),
            "tempo_events": len(take.tempos), "meter_events": len(take.meters),
        }
        if render_audio:
            audio = folder / f"{key}.wav"
            write_wav(audio, take)
            variants[key]["audio"] = audio.relative_to(output).as_posix()
            assets[key]["wav_sha256"] = sha(audio)
    matrix = folder / "matrix_trace.json"
    save_json(matrix, matrix_trace)
    previous = folder / "previous_gate_matrix_trace.json"
    save_json(previous, previous_matrix)
    save_json(folder / "trace.json", {"trial": trial, **traces})
    tempo = [value(trial["metrics"][key]["tempo"]["mae_bpm"]) for key in TAKES[2:]]
    return {
        "title": work["title"],
        "attribution": f'{work["composer"]} · {work["edition"]} · {work.get("license", "Public domain")}',
        "source_url": work["source_page"], "variants": variants, "assets": assets,
        "matrix_trace": matrix.relative_to(output).as_posix(), "matrix_trace_sha256": sha(matrix),
        "previous_gate_matrix_trace": previous.relative_to(output).as_posix(),
        "previous_gate_matrix_trace_sha256": sha(previous),
        "matrix_variants": {
            "gate": previous.relative_to(output).as_posix(),
            "recovery": matrix.relative_to(output).as_posix(),
        },
        "pulse_ticks": ticks, "ppq": takes[0].ppq,
        "summary": f"Masked tempo MAE: published {tempo[0]} · capped {tempo[1]} · gate {tempo[2]} · "
                   f"recovery {tempo[3]} BPM. All three capped-note takes have identical MIDI note events.",
    }


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate
    from coupled_midi.tempo_recovery import finish_recovery, load_recovery_models, prepare_recovery

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [work for work in provenance["works"] if only_work is None or work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    paths = input_paths(directory)
    if not development and len(seeds) < 2:
        raise ValueError("The held-out comparison requires at least two frozen seeds")
    freeze = None if development else recovery_freeze(freeze_path, paths, corpus, works, seeds)
    hashes = {
        method: {path.name: sha(path) for path in inputs}
        for method, inputs in paths.items() if method in NATIVE_METHODS
    }
    base_specs = load_models(BASELINE / "models")
    published_specs = load_coupled_models(HERE / "models")
    capped_specs = load_capped_models(directory)
    gate_specs = load_gate_models(directory)
    recovery_specs = load_recovery_models(directory)
    output.mkdir(parents=True, exist_ok=True)
    runtime = None
    native_cases = dict.fromkeys(NATIVE_METHODS, 0)
    trials, demos = [], {}

    def fit(method, candidates):
        nonlocal runtime
        payload = list(chain.from_iterable(case.models for case in candidates))
        if not payload:
            return [[] for case in candidates]
        native = infer_batch(payload)
        runtime = runtime or native["runtime"]
        if runtime != native["runtime"]:
            raise ValueError("Native runtime changed during the benchmark")
        native_cases[method] += len(native["results"])
        return list(partitions(candidates, native))

    for work in works:
        score, targets = load_work(corpus, work)
        plans = [mask_centers(score, targets, seed) for seed in seeds]
        cases = [prepare(score, base_specs, plan, "change_gap", seed)
                 for seed, plan in zip(seeds, plans, strict=True)]
        for case in cases:
            verify_mask(case, targets)
        baselines = fit("baseline", cases)
        published_cases = [
            prepare_pair(case, baseline, published_specs)
            for case, baseline in zip(cases, baselines, strict=True)
        ]
        published_fits = fit("coupled", published_cases)
        capped_cases = [
            prepare_capped(case, baseline, published, published_fit, capped_specs)
            for case, baseline, published, published_fit
            in zip(cases, baselines, published_cases, published_fits, strict=True)
        ]
        capped_fits = fit("capped", capped_cases)
        gate_cases = [
            prepare_gate(case, published, published_fit, capped, capped_fit, gate_specs)
            for case, published, published_fit, capped, capped_fit
            in zip(cases, published_cases, published_fits, capped_cases, capped_fits, strict=True)
        ]
        gate_fits = fit("gate", gate_cases)
        recovery_cases = [
            prepare_recovery(case, published, published_fit, capped, capped_fit, gate, gate_fit, recovery_specs)
            for case, published, published_fit, capped, capped_fit, gate, gate_fit in zip(
                cases, published_cases, published_fits, capped_cases, capped_fits, gate_cases, gate_fits, strict=True,
            )
        ]
        recovery_fits = fit("recovery", recovery_cases)

        for index, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            observed, published, prior = finish_pair(published_cases[index], published_fits[index])
            capped_observed, capped, cap = finish_capped(capped_cases[index], capped_fits[index])
            gate_observed, gated, gated_detail = finish_gate(gate_cases[index], gate_fits[index])
            recovery_observed, recovered, recovery_detail = finish_recovery(
                recovery_cases[index], recovery_fits[index],
            )
            if not (observed == capped_observed == gate_observed == recovery_observed):
                raise ValueError("The shared degraded take diverged between methods")
            for detail in (cap, gated_detail, recovery_detail):
                assert_paired(prior, detail)
            assert_attack_cap(prior, cap)
            traces = {"coupled": prior, "capped": cap, "gate": gated_detail, "recovery": recovery_detail}
            matrices = {key: traces[key]["matrix_trace"] for key in ("gate", "recovery")}
            traces = {
                key: {field: value for field, value in detail.items() if field != "matrix_trace"}
                for key, detail in traces.items()
            }
            takes = (score, observed, published, capped, gated, recovered)
            scores = {"observed": measure(score, observed, prior, targets, "observed")}
            for key, take in zip(TAKES[2:], takes[2:], strict=True):
                scores[key] = measure(score, take, traces[key], targets, "recovered")
            for row in scores.values():
                row["tempo"]["matched_delay"] = change_delay(row["tempo"])
            verify_note_replay(capped, gated, cap, gated_detail, scores["capped"], scores["gate"])
            verify_note_replay(capped, recovered, cap, recovery_detail, scores["capped"], scores["recovery"])
            activation = activation_facts(
                capped_cases[index].models[-1], capped_fits[index][-1]["posterior"],
                gate_cases[index], gate_fits[index], matrices["gate"],
                recovery_cases[index], recovery_fits[index], recovery_detail, matrices["recovery"],
            )
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in traces.items()},
                "extra_tempo_graphs": {"gate": len(gate_fits[index]), "recovery": len(recovery_fits[index])},
                "activation": activation, "metrics": scores,
            }
            trials.append(trial)
            if index == 0:
                demos[work["id"]] = demo(output, work, takes, trial, traces,
                                         matrices["recovery"], matrices["gate"], not midi_only)
        print(f"Completed {work['id']}", flush=True)

    active = [trial for trial in trials if trial["activation"]["active"]]
    novel = [trial for trial in trials if trial["activation"]["novel_to_gate"]]
    if not development and not active:
        raise ValueError("Held-out does not exercise meter-gate suppression and a distinct native posterior")
    report = {
        "schema": "gnn-domain-music/metrical-tempo-recovery-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": hashes, "demo_seed": seeds[0], "native_cases": native_cases, "trials": trials,
        "capped_note_replay_verified": True,
        "activation": {
            "active_trials": len(active),
            "total_trials": len(trials),
            "affected_works": sorted({trial["work"] for trial in active}),
            "active_summary": aggregate(active) if active else None,
            "novel_to_gate_trials": len(novel),
            "novel_to_gate_works": sorted({trial["work"] for trial in novel}),
            "novel_to_gate_summary": aggregate(novel) if novel else None,
        },
        "summary": aggregate(trials),
        "per_work": {work["id"]: aggregate([trial for trial in trials if trial["work"] == work["id"]])
                     for work in works},
        "demos": demos,
        "scoring": {
            "protocol": "Identical partial lane and clock masks. Source changes are hidden in two-quarter windows shifted by ±¼ or ±½ quarter.",
            "notes": "Masked attack and active precision, recall and F1; note timing uses uniquely paired attacks in the same masked grid cell. Meter-gated and recovery MIDI notes exactly equal capped MIDI notes.",
            "tempo": "BPM MAE uses masked frames. Target recovery requires both rates within one quarter of source change. Timing errors in ticks include only matched masked targets; unmatched counts remain in target denominators.",
            "pooling": "Micro-aggregated across trials. Seeds repeat each fixed work.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        from coupled_midi.matrix_dashboard import write_dashboard
        write_dashboard(output / "listen.html", list(demos.values()))
    print(f"{len(trials)} matched trials; {sum(native_cases.values())} native chains: {native_cases}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=BASELINE / "gate_challenge")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=HERE / "tempo-recovery-protocol.json")
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
