"""Benchmark a metrical tempo gate without changing the capped note take."""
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
TAKES = ("original", "observed", "coupled", "capped", "gate")
METHODS = TAKES[1:]
NATIVE_METHODS = ("baseline", "coupled", "capped", "gate")


def input_paths(directory):
    earlier = model_inputs(directory)
    return {
        "baseline": earlier["baseline"], "coupled": earlier["coupled"],
        "capped": earlier["refined"], "gate": [directory / "tempo_gate.gnn.md"],
    }


def gate_freeze(path, model_paths, corpus, works, seeds):
    earlier = [
        work for name in ("corpus", "heldout", "fresh", "reserve", "audit")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    required = [
        ROOT / name for name in (
            "coupled_midi/tempo_gate.py", "coupled_midi/capped.py", "coupled_midi/capped_benchmark.py",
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


def demo(output, work, takes, trial, traces, matrix_trace, render_audio):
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
    save_json(folder / "trace.json", {"trial": trial, **traces})
    tempo = [value(trial["metrics"][key]["tempo"]["mae_bpm"]) for key in TAKES[2:]]
    return {
        "title": work["title"],
        "attribution": f'{work["composer"]} · {work["edition"]} · {work.get("license", "Public domain")}',
        "source_url": work["source_page"], "variants": variants, "assets": assets,
        "matrix_trace": matrix.relative_to(output).as_posix(), "matrix_trace_sha256": sha(matrix),
        "pulse_ticks": ticks, "ppq": takes[0].ppq,
        "summary": f"Masked tempo MAE: published {tempo[0]} · capped {tempo[1]} · gate {tempo[2]} BPM. "
                   "Capped and gate MIDI use identical note events.",
    }


def run(output, corpus, directory, seeds, freeze_path, development, only_work, midi_only):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.tempo_gate import finish_gate, load_gate_models, prepare_gate

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [work for work in provenance["works"] if only_work is None or work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    paths = input_paths(directory)
    if not development and len(seeds) < 2:
        raise ValueError("The held-out comparison requires at least two frozen seeds")
    freeze = None if development else gate_freeze(freeze_path, paths, corpus, works, seeds)
    hashes = {
        method: {path.name: sha(path) for path in inputs}
        for method, inputs in paths.items() if method in NATIVE_METHODS
    }
    base_specs = load_models(BASELINE / "models")
    published_specs = load_coupled_models(HERE / "models")
    capped_specs = load_capped_models(directory)
    gate_specs = load_gate_models(directory)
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

        for index, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            observed, published, prior = finish_pair(published_cases[index], published_fits[index])
            capped_observed, capped, cap = finish_capped(capped_cases[index], capped_fits[index])
            gate_observed, gated, gated_detail = finish_gate(gate_cases[index], gate_fits[index])
            if observed != capped_observed or observed != gate_observed:
                raise ValueError("The shared degraded take diverged between methods")
            assert_paired(prior, cap)
            assert_paired(prior, gated_detail)
            assert_attack_cap(prior, cap)
            gated_trace = {key: val for key, val in gated_detail.items() if key != "matrix_trace"}
            traces = {"coupled": prior, "capped": cap, "gate": gated_trace}
            takes = (score, observed, published, capped, gated)
            scores = {"observed": measure(score, observed, prior, targets, "observed")}
            for key, take in zip(TAKES[2:], takes[2:], strict=True):
                scores[key] = measure(score, take, traces[key], targets, "recovered")
            for row in scores.values():
                row["tempo"]["matched_delay"] = change_delay(row["tempo"])
            verify_note_replay(capped, gated, cap, gated_detail, scores["capped"], scores["gate"])
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in traces.items()},
                "extra_tempo_graphs": len(gate_fits[index]), "metrics": scores,
            }
            trials.append(trial)
            if index == 0:
                demos[work["id"]] = demo(output, work, takes, trial, traces,
                                         gated_detail["matrix_trace"], not midi_only)
        print(f"Completed {work['id']}", flush=True)

    report = {
        "schema": "gnn-domain-music/metrical-tempo-gate-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": hashes, "demo_seed": seeds[0], "native_cases": native_cases, "trials": trials,
        "capped_note_replay_verified": True,
        "summary": aggregate(trials),
        "per_work": {work["id"]: aggregate([trial for trial in trials if trial["work"] == work["id"]])
                     for work in works},
        "demos": demos,
        "scoring": {
            "protocol": "Identical partial lane and clock masks. Source changes are hidden in two-quarter windows shifted by ±¼ or ±½ quarter.",
            "notes": "Masked attack and active precision, recall and F1; note timing uses uniquely paired attacks in the same masked grid cell. Gated MIDI notes exactly equal capped MIDI notes.",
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
    parser.add_argument("--corpus", type=Path, default=BASELINE / "tempo_holdout")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=HERE / "tempo-gate-protocol.json")
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
