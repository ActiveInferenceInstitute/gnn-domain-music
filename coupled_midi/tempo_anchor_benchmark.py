"""Compare frozen tempo recovery and anchor inference under identical MIDI masks."""
import argparse
from itertools import chain
import json
from pathlib import Path

from coupled_midi.benchmark import BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE
from coupled_midi.benchmark import assert_paired, mask_centers, partitions, verify_mask
from coupled_midi.capped_benchmark import assert_attack_cap
from coupled_midi.refined_benchmark import PUBLISHED_COUPLED, require_fresh, verify_freeze
from coupled_midi.tempo_gate_benchmark import change_delay, measure, value, verify_note_replay
from coupled_midi.tempo_recovery_benchmark import changed_rows, input_paths
from coupled_midi.tempo_recovery_benchmark import interleave_posterior, posterior_delta
from real_midi.audition import Timeline, write_wav
from real_midi.engine import infer_batch, load_models, prepare
from real_midi.score import write_score
from real_midi.study import load_work, parse_seeds, pooled, save_json, sha

ROOT = HERE.parent
TAKES = ("original", "observed", "coupled", "capped", "gate", "recovery", "anchor")
NATIVE_METHODS = ("baseline", *TAKES[2:])


def anchor_freeze(path, model_paths, corpus, works, seeds):
    earlier = [
        work for name in ("corpus", "heldout", "fresh", "reserve", "audit", "tempo_holdout",
                          "gate_challenge", "recovery_challenge")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    required = [
        ROOT / name for name in (
            "coupled_midi/tempo_anchor.py", "coupled_midi/tempo_recovery.py", "coupled_midi/tempo_gate.py",
            "coupled_midi/tempo_recovery_benchmark.py", "coupled_midi/tempo_gate_benchmark.py",
            "coupled_midi/capped.py", "coupled_midi/capped_benchmark.py", "coupled_midi/benchmark.py",
            "coupled_midi/refined_benchmark.py", "coupled_midi/model.py", "coupled_midi/guarded.py",
            "coupled_midi/refined.py", "coupled_midi/refined_tempo.py",
            "real_midi/engine.py", "real_midi/study.py", "real_midi/score.py", "real_midi/audition.py",
            "playback/run.py", "playback/infer.jl",
        )
    ]
    required.extend((Path(__file__), corpus / "provenance.json"))
    required.extend(corpus / work["file"] for work in works)
    required.extend(chain.from_iterable(model_paths.values()))
    return verify_freeze(path, required, seeds)


def native_posterior(stage, fits, trace):
    if len(stage.models) != len(fits) or len(fits) > 1:
        raise ValueError("A tempo stage can emit at most one matching native tempo graph")
    result = fits[0] if fits else stage.reused
    flattened = interleave_posterior(trace)
    if result is None or flattened != result["posterior"]:
        raise ValueError("Exported matrix does not expose its exact native posterior")
    return flattened


def activation(case, recovery, recovery_fit, recovery_trace, anchor, anchor_fit, anchor_trace, before, after):
    old = native_posterior(recovery, recovery_fit, recovery_trace)
    new = native_posterior(anchor, anchor_fit, anchor_trace)
    if recovery_trace["ticks"] != anchor_trace["ticks"] or recovery_trace["state_labels"] != anchor_trace["state_labels"]:
        raise ValueError("Anchor changed the tempo state grid used in the comparison")
    rows = changed_rows(recovery.tempo, anchor.tempo)
    delta = posterior_delta(old, new)
    runs = list(anchor.added_runs)
    last_unobserved = not case.tempo["visible"][-1]
    changed_tempo = before.tempos != after.tempos
    if last_unobserved and runs:
        raise ValueError("No right-anchor run may use an unobserved last sample")
    if not runs and (rows or delta or changed_tempo or anchor_fit):
        raise ValueError("An unadmitted anchor changed the tempo model or its output")
    affected = [frame for frame in rows if any(begin <= frame <= end for begin, end in runs)]
    return {
        "novel_native_posterior": bool(anchor_fit and affected and delta > 1e-8),
        "terminal_anchor_runs": runs,
        "last_sample_unobserved": last_unobserved,
        "changed_likelihood_rows": rows,
        "changed_rows_in_anchor_runs": affected,
        "maximum_posterior_delta": delta,
        "new_tempo_graphs": len(anchor_fit),
        "changed_rendered_tempo": changed_tempo,
    }


def aggregate(trials):
    out = {}
    for key in TAKES[1:]:
        tempo = [trial["metrics"][key]["tempo"] for trial in trials]
        row = pooled(trials, key)
        row["tempo"]["significant_transitions"] = {
            field: sum(item["significant_transitions"][field] for item in tempo)
            for field in tempo[0]["significant_transitions"]
        }
        row["tempo"]["matched_delay"] = change_delay({
            "target_changes": list(chain.from_iterable(item["target_changes"] for item in tempo)),
        })
        out[key] = row
    return out


def demo(output, work, takes, trial, details, matrices, render_audio):
    folder = output / work["id"]
    folder.mkdir(parents=True, exist_ok=True)
    ticks = matrices["anchor"]["ticks"]
    variants, assets, references = {}, {}, {}
    for key, trace in matrices.items():
        if trace["ticks"] != ticks:
            raise ValueError("Dashboard matrices must share a pulse grid")
        path = folder / ("matrix_trace.json" if key == "anchor" else f"{key}_matrix_trace.json")
        save_json(path, trace)
        references[key] = path.relative_to(output).as_posix()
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
    save_json(folder / "trace.json", {"trial": trial, **details})
    recovery, anchor = (value(trial["metrics"][key]["tempo"]["mae_bpm"]) for key in ("recovery", "anchor"))
    return {
        "title": work["title"],
        "attribution": f'{work["composer"]} · {work["edition"]} · {work.get("license", "Public domain")}',
        "source_url": work["source_page"], "variants": variants, "assets": assets,
        "matrix_trace": references["anchor"], "matrix_trace_sha256": sha(output / references["anchor"]),
        "matrix_variants": references, "matrix_variant_sha256": {k: sha(output / v) for k, v in references.items()},
        "pulse_ticks": ticks, "ppq": takes[0].ppq,
        "summary": f"Masked tempo MAE: recovery {recovery} BPM, anchor {anchor} BPM. "
                   "All capped-note takes retain the same note events.",
    }


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.tempo_anchor import finish_anchor, load_anchor_models, prepare_anchor
    from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate
    from coupled_midi.tempo_recovery import finish_recovery, load_recovery_models, prepare_recovery

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [work for work in provenance["works"] if only_work is None or work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    if not development and len(seeds) < 2:
        raise ValueError("The held-out comparison requires at least two frozen seeds")
    paths = input_paths(directory) | {"anchor": [directory / "tempo_anchor.gnn.md"]}
    freeze = None if development else anchor_freeze(freeze_path, paths, corpus, works, seeds)
    hashes = {key: {path.name: sha(path) for path in models} for key, models in paths.items()}

    base_specs = load_models(BASELINE / "models")
    stages = (
        ("coupled", load_coupled_models(HERE / "models"), prepare_pair, finish_pair),
        ("capped", load_capped_models(directory), prepare_capped, finish_capped),
        ("gate", load_gate_models(directory), prepare_gate, finish_gate),
        ("recovery", load_recovery_models(directory), prepare_recovery, finish_recovery),
        ("anchor", load_anchor_models(directory), prepare_anchor, finish_anchor),
    )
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
        past = [cases, fit("baseline", cases)]
        stage_cases, stage_fits = {}, {}
        for key, specs, prepare_stage, _ in stages:
            # Coupled uses baseline marginals; subsequent stages use the case,
            # then each previous prepared stage and its paired native marginals.
            args = past if key == "coupled" else past[:1] + past[2:]
            if key == "capped":
                args = past
            stage = [prepare_stage(*trial, specs) for trial in zip(*args, strict=True)]
            fitted = fit(key, stage)
            stage_cases[key], stage_fits[key] = stage, fitted
            past.extend((stage, fitted))

        for index, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            finished = {key: finish_stage(stage_cases[key][index], stage_fits[key][index])
                        for key, _, _, finish_stage in stages}
            observed, _, prior = finished["coupled"]
            if any(observed != row[0] for row in finished.values()):
                raise ValueError("The shared degraded take diverged between methods")
            for _, _, detail in finished.values():
                assert_paired(prior, detail)
            assert_attack_cap(prior, finished["capped"][2])

            matrices = {key: finished[key][2]["matrix_trace"] for key in ("gate", "recovery", "anchor")}
            details = {
                key: {field: val for field, val in detail.items() if field != "matrix_trace"}
                for key, (_, _, detail) in finished.items()
            }
            takes = (score, observed, *(finished[key][1] for key in TAKES[2:]))
            scores = {"observed": measure(score, observed, prior, targets, "observed")}
            for key in TAKES[2:]:
                scores[key] = measure(score, finished[key][1], details[key], targets, "recovered")
            for row in scores.values():
                row["tempo"]["matched_delay"] = change_delay(row["tempo"])
            for key in ("gate", "recovery", "anchor"):
                verify_note_replay(finished["capped"][1], finished[key][1], details["capped"],
                                   details[key], scores["capped"], scores[key])
            active = activation(
                cases[index], stage_cases["recovery"][index], stage_fits["recovery"][index], matrices["recovery"],
                stage_cases["anchor"][index], stage_fits["anchor"][index], matrices["anchor"],
                finished["recovery"][1], finished["anchor"][1],
            )
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in details.items()},
                "anchor": details["anchor"]["anchor"], "activation": active, "metrics": scores,
            }
            trials.append(trial)
            if index == 0:
                demos[work["id"]] = demo(output, work, takes, trial, details, matrices, not midi_only)
        print(f"Completed {work['id']}", flush=True)

    active = [trial for trial in trials if trial["activation"]["novel_native_posterior"]]
    if not development and not active:
        raise ValueError("Held-out does not exercise a distinct native anchor posterior")
    report = {
        "schema": "gnn-domain-music/tempo-anchor-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": hashes, "demo_seed": seeds[0], "native_cases": native_cases, "trials": trials,
        "capped_note_replay_verified": True,
        "activation": {
            "native_changed_trials": len(active), "total_trials": len(trials),
            "admitted_anchor_trials": sum(bool(t["activation"]["terminal_anchor_runs"]) for t in trials),
            "unobserved_last_sample_controls": sum(t["activation"]["last_sample_unobserved"] for t in trials),
            "rendered_tempo_changed_trials": sum(t["activation"]["changed_rendered_tempo"] for t in trials),
            "affected_works": sorted({t["work"] for t in active}),
            "active_summary": aggregate(active) if active else None,
        },
        "summary": aggregate(trials),
        "per_work": {work["id"]: aggregate([t for t in trials if t["work"] == work["id"]]) for work in works},
        "demos": demos,
        "scoring": {
            "protocol": "Identical partial lane and clock masks. Source changes are hidden in two-quarter windows shifted by ±¼ or ±½ quarter.",
            "notes": "Masked attack and active precision, recall, F1, and timing of uniquely paired attacks in a masked cell. Later-stage notes and meter exactly match capped MIDI.",
            "tempo": "Masked BPM MAE; target recovery requires both rates within one quarter of the source change. Signed and absolute tick errors cover matched masked targets only.",
            "pooling": "Micro-aggregated across trials; each seed repeats the same fixed excerpts.",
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
    parser.add_argument("--corpus", type=Path, default=BASELINE / "anchor_challenge")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=HERE / "tempo-anchor-protocol.json")
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
