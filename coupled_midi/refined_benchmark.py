"""Compare the independent, published coupled and refined MIDI reconstructions."""

import argparse
from itertools import chain
import json
from pathlib import Path

from coupled_midi.benchmark import (
    BASELINE, HERE, PROTOCOL, PUBLISHED_BASELINE, assert_paired, mask_centers,
    paired_metrics, partitions, verify_mask,
)
from real_midi.audition import write_wav
from real_midi.engine import finish, infer_batch, load_models, prepare
from real_midi.score import write_score
from real_midi.study import load_work, parse_seeds, pooled, save_json, sha

ROOT = HERE.parent
FRESH = BASELINE / "fresh"
PUBLISHED_COUPLED = "318e889557381476774c692f67863cd497c564fa"
TAKES = ("original", "observed", "baseline", "coupled", "refined")


def require_fresh(works, earlier):
    """Disallow the previous editions by ID, publisher locator or exact bytes."""
    for key in ("id", "sha256", "source_page", "midi_url"):
        prior = {work.get(key) for work in earlier if work.get(key)}
        if any(work.get(key) in prior for work in works):
            raise ValueError(f"Held-out corpus shares {key} with an earlier evaluation")


def verify_freeze(path, required, seeds):
    freeze = json.loads(path.read_bytes())
    pinned = freeze["sha256"]
    root = ROOT.resolve()
    paths = {root / name: expected for name, expected in pinned.items()}
    for relative, expected in pinned.items():
        item = Path(relative)
        if item.is_absolute() or ".." in item.parts or (root / item).resolve() != root / item:
            raise ValueError(f"Freeze path must be a canonical repository-relative file: {item}")
        if sha(root / item) != expected:
            raise ValueError(f"Frozen file changed: {item}")
    missing = [str(item) for item in required if item.resolve() not in paths]
    if missing:
        raise ValueError(f"Freeze omits required inputs: {', '.join(missing)}")
    if tuple(freeze["heldout_seeds"]) != tuple(seeds):
        raise ValueError("Held-out seed order differs from the freeze")
    return {"sha256": sha(path), "inputs": pinned, "heldout_seeds": list(seeds)}


def aggregate(trials):
    result = {}
    for method in TAKES[1:]:
        scores = pooled(trials, method)
        unmatched = [trial["metrics"][method]["tempo"]["significant_transitions"] for trial in trials]
        scores["tempo"]["significant_transitions"] = {
            key: sum(value[key] for value in unmatched) for key in unmatched[0]
        }
        result[method] = scores
    return result


def format_metric(value):
    return "n/a" if value is None else f"{value:.2f}"


def demo(output, work, takes, trial, traces, render_audio):
    folder = output / work["id"]
    folder.mkdir(parents=True, exist_ok=True)
    variants, assets = {}, {}
    for name, take in zip(TAKES, takes, strict=True):
        midi = folder / f"{name}.mid"
        write_score(midi, take)
        variants[name] = {"midi": midi.relative_to(output).as_posix()}
        assets[name] = {
            "midi_sha256": sha(midi), "notes": len(take.notes),
            "tempo_events": len(take.tempos), "meter_events": len(take.meters),
        }
        if render_audio:
            audio = folder / f"{name}.wav"
            write_wav(audio, take)
            variants[name]["audio"] = audio.relative_to(output).as_posix()
            assets[name]["wav_sha256"] = sha(audio)
    save_json(folder / "trace.json", {"trial": trial, **traces})
    metrics = trial["metrics"]
    previous, refined = (metrics[method] for method in ("coupled", "refined"))
    attack = [format_metric(method["notes"]["attack"]["f1"]) for method in (previous, refined)]
    active = [format_metric(method["notes"]["active"]["f1"]) for method in (previous, refined)]
    bpm = [format_metric(method["tempo"]["mae_bpm"]) for method in (previous, refined)]
    attribution = f'{work["composer"]} · {work["edition"]} · {work.get("license", "Public domain")}'
    return {
        "title": work["title"], "attribution": attribution, "source_url": work["source_page"],
        "variants": variants, "assets": assets,
        "summary": f"Published → refined · attack F1 {attack[0]} → {attack[1]} · "
                   f"active F1 {active[0]} → {active[1]} · tempo error {bpm[0]} → {bpm[1]} BPM",
    }


def run(output, seeds, corpus, model_directory, midi_only=False, development=False,
        freeze_path=None, only_work=None):
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair
    from coupled_midi.refined import finish_refined, load_refined_models, prepare_refined

    provenance_path = corpus / "provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    works = provenance["works"]
    if only_work:
        works = [work for work in works if work["id"] == only_work]
    if not works:
        raise ValueError("No registered work matched the selection")
    baseline_directory, coupled_directory = BASELINE / "models", HERE / "models"
    base_specs = load_models(baseline_directory)
    coupled_specs = load_coupled_models(coupled_directory)
    refined_specs = load_refined_models(model_directory)
    model_paths = {
        "baseline": sorted(baseline_directory.glob("*.gnn.md")),
        "coupled": [coupled_directory / f"{name}.gnn.md" for name in ("attack", "tempo_boundary")],
        "refined": sorted(model_directory.glob("refined_*.gnn.md")),
    }
    if not model_paths["refined"]:
        raise ValueError("Expected refined_*.gnn.md model files")
    freeze = None
    if not development:
        earlier = list(chain.from_iterable(
            json.loads((BASELINE / name / "provenance.json").read_bytes())["works"]
            for name in ("corpus", "heldout")
        ))
        require_fresh(works, earlier)
        required = list(chain.from_iterable(model_paths.values())) + [
            provenance_path, Path(__file__), HERE / "refined.py", HERE / "refined_tempo.py",
        ]
        freeze = verify_freeze(freeze_path or HERE / "refined-protocol.json", required, seeds)
    hashes = {method: {path.name: sha(path) for path in paths} for method, paths in model_paths.items()}
    output.mkdir(parents=True, exist_ok=True)
    trials, entries = [], {}
    runtime = None
    native_cases = {method: 0 for method in ("baseline", "coupled", "refined")}
    for work in works:
        score, targets = load_work(corpus, work)
        plans = [mask_centers(score, targets, seed) for seed in seeds]
        cases = [prepare(score, base_specs, plan, "change_gap", seed) for seed, plan in zip(seeds, plans, strict=True)]
        for case in cases:
            verify_mask(case, targets)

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

        baseline_fits = fit("baseline", cases)
        coupled_cases = [prepare_pair(case, fit_, coupled_specs)
                         for case, fit_ in zip(cases, baseline_fits, strict=True)]
        coupled_fits = fit("coupled", coupled_cases)
        refined_cases = [prepare_refined(case, base_fit, prior, prior_fit, refined_specs)
                         for case, base_fit, prior, prior_fit
                         in zip(cases, baseline_fits, coupled_cases, coupled_fits, strict=True)]
        refined_fits = fit("refined", refined_cases)

        for seed, plan, case, base_fit, prior, prior_fit, candidate, new_fit in zip(
            seeds, plans, cases, baseline_fits, coupled_cases, coupled_fits, refined_cases, refined_fits, strict=True,
        ):
            observed, baseline, base_detail = finish(case, base_fit)
            previous_observed, published, published_detail = finish_pair(prior, prior_fit)
            new_observed, refined, refined_detail = finish_refined(candidate, new_fit)
            if observed != previous_observed or observed != new_observed:
                raise ValueError("The shared degraded take diverged between methods")
            assert_paired(base_detail, refined_detail)
            scores = paired_metrics(score, observed, baseline, published, base_detail, published_detail, targets)
            candidate_scores = paired_metrics(score, observed, baseline, refined, base_detail, refined_detail, targets)
            scores["refined"] = candidate_scores["coupled"]
            traces = {"baseline": base_detail, "coupled": published_detail, "refined": refined_detail}
            trial = {
                "work": work["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {name: trace["native_max_error"] for name, trace in traces.items()},
                "metrics": scores,
            }
            trials.append(trial)
            if seed == seeds[0]:
                entries[work["id"]] = demo(output, work, (score, observed, baseline, published, refined),
                                           trial, traces, not midi_only)
        print(f"Completed {work['id']}", flush=True)

    report = {
        "schema": "gnn-domain-music/refined-fresh-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "freeze": freeze, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "published_coupled_revision": PUBLISHED_COUPLED,
        "model_sha256": hashes, "demo_seed": seeds[0], "native_cases": native_cases, "trials": trials,
        "summary": aggregate(trials),
        "per_work": {work["id"]: aggregate([trial for trial in trials if trial["work"] == work["id"]])
                     for work in works},
        "demos": entries,
        "scoring": {
            "protocol": "The three methods receive identical partial lane and clock masks. Registered source changes stay hidden within two-quarter windows shifted by ±¼ or ±½ quarter.",
            "notes": "Attack and active precision, recall and F1 use masked cells. Onset timing uses uniquely paired attacks in the same masked grid cell.",
            "tempo": "BPM MAE uses masked sample frames. Target recovery requires both rates within one quarter of the change. Significant unmatched jumps are one-to-one matched at ≥5 BPM.",
            "pooling": "Micro-aggregated over fixed excerpts and mask seeds. Seeds repeat the same source works.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        from coupled_midi.refined_listen import write_page
        write_page(output / "listen.html", list(entries.values()))
    print(f"{len(trials)} matched trials; {sum(native_cases.values())} native chains: {native_cases}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=FRESH)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--only-work")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.corpus, args.models, args.midi_only, args.development,
        args.freeze, args.only_work)


if __name__ == "__main__":
    main()
