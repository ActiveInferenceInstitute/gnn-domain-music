"""Run a fresh audit challenge with the published and capped recovery models."""

import argparse
from itertools import chain
import json
from pathlib import Path

from coupled_midi.benchmark import (
    BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE, assert_paired, mask_centers,
    paired_metrics, partitions, verify_mask,
)
from coupled_midi.refined_benchmark import (
    PUBLISHED_COUPLED, aggregate, demo, require_fresh, verify_freeze,
)
from coupled_midi.refined_listen import write_page
from real_midi.engine import finish, infer_batch, load_models, prepare
from real_midi.study import load_work, parse_seeds, save_json, sha

ROOT = HERE.parent


def model_inputs(model_directory):
    return {
        "baseline": sorted((BASELINE / "models").glob("*.gnn.md")),
        "coupled": [HERE / "models" / f"{name}.gnn.md" for name in ("attack", "tempo_boundary")],
        "refined": [
            model_directory / "capped_attack.gnn.md",
            model_directory / "guarded_attack.gnn.md",
            model_directory / "refined_attack.gnn.md",
            model_directory / "refined_tempo.gnn.md",
        ],
    }


def audit_freeze(path, model_paths, corpus, works, seeds):
    earlier = [
        work for name in ("corpus", "heldout", "fresh", "reserve")
        for work in json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
    ]
    require_fresh(works, earlier)
    required = [
        ROOT / name for name in (
            "coupled_midi/capped.py", "coupled_midi/refined_benchmark.py", "coupled_midi/guarded.py",
            "coupled_midi/benchmark.py", "coupled_midi/model.py", "coupled_midi/refined.py",
            "coupled_midi/refined_tempo.py", "real_midi/engine.py", "real_midi/study.py",
            "real_midi/score.py", "playback/run.py", "playback/infer.jl",
        )
    ]
    required.extend([Path(__file__), corpus / "provenance.json"])
    required.extend(corpus / work["file"] for work in works)
    required.extend(chain.from_iterable(model_paths.values()))
    return verify_freeze(path, required, seeds)


def write_capped_page(path, entries):
    write_page(path, entries)
    html = path.read_text(encoding="utf-8")
    html = html.replace("Refined reconstruction", "Capped reconstruction")
    html = html.replace("Refining note and tempo recovery", "Capped note and tempo recovery")
    path.write_text(html, encoding="utf-8")


def assert_attack_cap(published, candidate):
    """Compare the rendered, quantized attack cells used by unchanged scoring."""
    old = published["note"]
    new = candidate["note"]
    for lane, cues in old["observed"].items():
        for index, (cue, before, after) in enumerate(zip(
            cues, old["recovered"][lane], new["recovered"][lane], strict=True,
        )):
            if cue is None and after == 1 and before != 1:
                raise ValueError(f"Attack cap added a masked predicted attack at {lane}:{index}")


def run(output, corpus, model_directory, seeds, freeze_path, development, only_work, midi_only):
    from coupled_midi.capped import finish_capped, load_capped_models, prepare_capped
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [work for work in provenance["works"] if not only_work or work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    paths = model_inputs(model_directory)
    freeze = None if development else audit_freeze(freeze_path, paths, corpus, works, seeds)
    hashes = {method: {path.name: sha(path) for path in inputs} for method, inputs in paths.items()}

    base_specs = load_models(BASELINE / "models")
    published_specs = load_coupled_models(HERE / "models")
    candidate_specs = load_capped_models(model_directory)
    output.mkdir(parents=True, exist_ok=True)
    runtime = None
    native_cases = dict.fromkeys(paths, 0)
    trials, demos = [], {}

    def fit(method, cases):
        nonlocal runtime
        payload = list(chain.from_iterable(case.models for case in cases))
        if not payload:
            return [[] for case in cases]
        native = infer_batch(payload)
        runtime = runtime or native["runtime"]
        if runtime != native["runtime"]:
            raise ValueError("Native runtime changed during the comparison")
        native_cases[method] += len(native["results"])
        return list(partitions(cases, native))

    for work in works:
        score, targets = load_work(corpus, work)
        plans = [mask_centers(score, targets, seed) for seed in seeds]
        cases = [prepare(score, base_specs, plan, "change_gap", seed)
                 for seed, plan in zip(seeds, plans, strict=True)]
        for case in cases:
            verify_mask(case, targets)
        baseline_fits = fit("baseline", cases)
        published_cases = [prepare_pair(case, result, published_specs)
                           for case, result in zip(cases, baseline_fits, strict=True)]
        published_fits = fit("coupled", published_cases)
        capped_cases = [
            prepare_capped(case, base_fit, prev_case, prev_fit, candidate_specs)
            for case, base_fit, prev_case, prev_fit
            in zip(cases, baseline_fits, published_cases, published_fits, strict=True)
        ]
        capped_fits = fit("refined", capped_cases)
        for i, (seed, plan) in enumerate(zip(seeds, plans, strict=True)):
            observed, baseline, before = finish(cases[i], baseline_fits[i])
            published_observed, published, previous = finish_pair(published_cases[i], published_fits[i])
            capped_observed, capped, candidate = finish_capped(capped_cases[i], capped_fits[i])
            if observed != published_observed or observed != capped_observed:
                raise ValueError("The shared degraded take diverged between methods")
            assert_paired(before, candidate)
            assert_attack_cap(previous, candidate)
            scores = paired_metrics(score, observed, baseline, published, before, previous, targets)
            scores["refined"] = paired_metrics(
                score, observed, baseline, capped, before, candidate, targets,
            )["coupled"]
            traces = {"baseline": before, "coupled": previous, "refined": candidate}
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {key: trace["native_max_error"] for key, trace in traces.items()},
                "metrics": scores,
            }
            trials.append(trial)
            if i == 0:
                entry = demo(output, work, (score, observed, baseline, published, capped),
                             trial, traces, not midi_only)
                entry["summary"] = entry["summary"].replace("Published → refined", "Published → capped", 1)
                demos[work["id"]] = entry
        print(f"Completed {work['id']}", flush=True)

    report = {
        "schema": "gnn-domain-music/capped-audit-v1", "runtime": runtime, "profile": PROTOCOL,
        "candidate_method": "capped", "candidate_take": "refined", "holdout": not development,
        "rendered_masked_attack_cap_verified": True,
        "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": hashes, "demo_seed": seeds[0], "native_cases": native_cases, "trials": trials,
        "max_error_vs_reference": {
            key: max(trial["max_error_vs_reference"][key] for trial in trials) for key in native_cases
        },
        "source_counts": {
            "works": len(works), "trials": len(trials),
            "registered_tempo_targets": sum(len(work["change_ticks"]["tempo"]) for work in works),
            "registered_meter_targets": sum(len(work["change_ticks"]["meter"]) for work in works),
        },
        "summary": aggregate(trials),
        "per_work": {work["id"]: aggregate([trial for trial in trials if trial["work"] == work["id"]])
                     for work in works},
        "demos": demos,
        "scoring": {
            "protocol": "Identical partial lane and clock masks. Source changes are hidden in two-quarter windows shifted by ±¼ or ±½ quarter.",
            "notes": "Attack and active precision, recall and F1 use masked cells. Onset timing uses uniquely paired attacks in the same masked grid cell.",
            "tempo": "BPM MAE uses masked frames. Target recovery requires both rates within one quarter of the change. Significant jumps are one-to-one matched at ≥5 BPM.",
            "pooling": "Micro-aggregated across trials. Seeds repeat each fixed source excerpt.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        write_capped_page(output / "listen.html", list(demos.values()))
    print(f"{len(trials)} matched trials; {sum(native_cases.values())} native chains: {native_cases}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=BASELINE / "audit")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=HERE / "capped-protocol.json")
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.corpus, args.models, args.seeds, args.freeze, args.development,
        args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
