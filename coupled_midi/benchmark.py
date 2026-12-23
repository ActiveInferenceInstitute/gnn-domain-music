"""Compare two RxInfer models under the same masked held-out score evidence."""
import argparse
from bisect import bisect_right
from itertools import chain
import json
from pathlib import Path
import random

from real_midi.audition import write_wav
from real_midi.engine import finish, infer_batch, load_models, prepare
from real_midi.score import write_score
from real_midi.study import bpm, load_work, metrics, onset_timing, parse_seeds, pooled, save_json, sha

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "real_midi"
TAKES = ("original", "observed", "baseline", "coupled")
CHANNELS = ("tempo", "meter")
PROTOCOL = "asymmetric-change-gap-v1"
PUBLISHED_BASELINE = "456b91195d31ec897d4fdd4a36e68c0b8a22f8af"


def mask_centers(score, targets, seed):
    """Keep every target inside a two-quarter gap, varying its position in that gap."""
    rng = random.Random(seed ^ 0x4D494449)
    shifts = (-2, -1, 1, 2)
    offsets = {
        tick: round(rng.choice(shifts) * score.ppq / 4)
        for tick in sorted(set(chain.from_iterable(targets.values())))
    }
    # The old engine inserts an artificial middle gap for an empty channel.
    # A center two quarters before the excerpt instead leaves that channel visible.
    return {
        name: [tick + offsets[tick] for tick in targets[name]] or [-2 * score.ppq]
        for name in CHANNELS
    }


def verify_mask(case, targets):
    for name in CHANNELS:
        visible = getattr(case, name)["visible"]
        if not targets[name] and not all(visible):
            raise ValueError(f"Unexpected masking in the control {name} map")
        ticks = [case.pulse.tick(i) for i in range(case.pulse.size)]
        for tick in targets[name]:
            i = bisect_right(ticks, tick) - 1
            j = case.pulse.first_sample_at_or_after(tick)
            if i < 0 or visible[i] or visible[j]:
                raise ValueError(f"{name} source change at {tick} escaped the evidence mask")


def assert_paired(reference, comparison):
    for name, keys in (("note", ("truth", "observed")),
                       ("tempo", ("truth", "visible", "ticks")), ("meter", ("truth", "visible", "ticks"))):
        for key in keys:
            if reference[name][key] != comparison[name][key]:
                raise ValueError(f"Coupled reconstruction changed paired {name}.{key} evidence")


def tempo_false_transitions(detail, key, ppq, threshold=5):
    """Count significant output jumps inside masked frames without a compatible reference jump."""
    ticks = detail["ticks"]
    visible = detail["visible"]

    def changes(events):
        return [(b[0], bpm(a[1]), bpm(b[1])) for a, b in zip(events, events[1:])
                if abs(bpm(a[1]) - bpm(b[1])) >= threshold]

    source = changes(detail["source_events"])
    output = [
        (tick, a, b) for tick, a, b in changes(detail[f"{key}_events"])
        if ticks[0] <= tick <= ticks[-1] and not visible[bisect_right(ticks, tick) - 1]
    ]
    remaining = list(source)
    matched = 0
    for tick, a, b in sorted(output):
        eligible = [(abs(tick - target), i) for i, (target, prior, after) in enumerate(remaining)
                    if abs(tick - target) <= ppq and abs(a - prior) <= threshold and abs(b - after) <= threshold]
        if eligible:
            _, i = min(eligible)
            remaining.pop(i)
            matched += 1
    return {"significant_in_mask": len(output), "matched_to_reference": matched,
            "unmatched_in_mask": len(output) - matched}


def paired_metrics(score, observed, baseline, coupled, details, improved, targets):
    assert_paired(details, improved)
    previous = metrics(details, targets, score.ppq)
    current = metrics(improved, targets, score.ppq)
    estimates = {
        "observed": (observed, details, previous["observed"], "observed"),
        "baseline": (baseline, details, previous["recovered"], "recovered"),
        "coupled": (coupled, improved, current["recovered"], "recovered"),
    }
    output = {}
    for label, (take, detail, row, key) in estimates.items():
        row["onset_timing"] = onset_timing(score, take, detail["note"])
        row["tempo"]["significant_transitions"] = tempo_false_transitions(detail["tempo"], key, score.ppq)
        output[label] = row
    return output


def aggregate(trials):
    results = {}
    for label in TAKES[1:]:
        row = pooled(trials, label)
        values = [trial["metrics"][label]["tempo"]["significant_transitions"] for trial in trials]
        row["tempo"]["significant_transitions"] = {
            key: sum(v[key] for v in values) for key in values[0]
        }
        results[label] = row
    return results


def demo(output, row, takes, trial, baseline, coupled, render_audio):
    folder = output / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    variants = {}
    assets = {}
    for key, take in zip(TAKES, takes, strict=True):
        midi = folder / f"{key}.mid"
        write_score(midi, take)
        variants[key] = {"midi": midi.relative_to(output).as_posix()}
        assets[key] = {"midi_sha256": sha(midi), "notes": len(take.notes),
                       "tempo_events": len(take.tempos), "meter_events": len(take.meters)}
        if render_audio:
            audio = folder / f"{key}.wav"
            write_wav(audio, take)
            variants[key]["audio"] = audio.relative_to(output).as_posix()
            assets[key]["wav_sha256"] = sha(audio)
    save_json(folder / "trace.json", {"trial": trial, "baseline": baseline, "coupled": coupled})
    values = trial["metrics"]

    def format_metric(value):
        return "n/a" if value is None else f"{value:.2f}"

    attacks = [format_metric(values[method]["notes"]["attack"]["f1"]) for method in ("baseline", "coupled")]
    tempo = [format_metric(values[method]["tempo"]["mae_bpm"]) for method in ("baseline", "coupled")]
    return {
        "title": row["title"], "attribution": f"{row['composer']} · {row['edition']} · {row.get('license', 'Public domain')}",
        "source_url": row["source_page"], "variants": variants, "assets": assets,
        "summary": f"Masked attack F1 {attacks[0]} → {attacks[1]} · tempo error {tempo[0]} → {tempo[1]} BPM",
    }


def partitions(cases, native):
    if len(native["results"]) != sum(len(case.models) for case in cases):
        raise ValueError("Native result count differs from the submitted models")
    cursor = 0
    for case in cases:
        stop = cursor + len(case.models)
        yield native["results"][cursor:stop]
        cursor = stop


def run(output, seeds, corpus, model_directory, midi_only=False, development=False):
    from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    known = json.loads((BASELINE / "corpus/provenance.json").read_bytes())["works"]
    if not development:
        known_hashes = {w["sha256"] for w in known}
        known_ids = {w["id"] for w in known}
        if any(w["sha256"] in known_hashes or w["id"] in known_ids for w in provenance["works"]):
            raise ValueError("Holding out the development corpus requires distinct source files")
    base_specs = load_models(BASELINE / "models")
    coupled_specs = load_coupled_models(model_directory)
    specification_hashes = {
        "baseline": {path.name: sha(path) for path in sorted((BASELINE / "models").glob("*.gnn.md"))},
        "coupled": {path.name: sha(path) for path in sorted(model_directory.glob("*.gnn.md"))},
    }
    output.mkdir(parents=True, exist_ok=True)

    trials = []
    entries = {}
    runtime = None
    chains = {"baseline": 0, "coupled": 0}
    for row in provenance["works"]:
        score, targets = load_work(corpus, row)
        plans = [mask_centers(score, targets, seed) for seed in seeds]
        cases = [prepare(score, base_specs, plan, "change_gap", seed) for seed, plan in zip(seeds, plans, strict=True)]
        for case in cases:
            verify_mask(case, targets)
        native = infer_batch(list(chain.from_iterable(case.models for case in cases)))
        baselines = list(partitions(cases, native))
        candidates = [
            prepare_pair(case, results, coupled_specs) for case, results in zip(cases, baselines, strict=True)
        ]
        fitted = infer_batch(list(chain.from_iterable(case.models for case in candidates)))
        chains["baseline"] += len(native["results"])
        chains["coupled"] += len(fitted["results"])
        runtime = runtime or native["runtime"]
        if runtime != native["runtime"] or runtime != fitted["runtime"]:
            raise ValueError("Native runtime changed during the paired benchmark")

        for seed, plan, case, baseline_fit, candidate, coupled_fit in zip(
                seeds, plans, cases, baselines, candidates, partitions(candidates, fitted), strict=True):
            observed, baseline, detail = finish(case, baseline_fit)
            candidate_observed, coupled, improved = finish_pair(candidate, coupled_fit)
            if observed != candidate_observed:
                raise ValueError("The shared degraded take diverged between models")
            trial = {
                "work": row["id"], "seed": seed, "source_targets": targets, "mask_centers": plan,
                "max_error_vs_reference": {"baseline": detail["native_max_error"],
                                           "coupled": improved["native_max_error"]},
                "metrics": paired_metrics(score, observed, baseline, coupled, detail, improved, targets),
            }
            trials.append(trial)
            if seed == seeds[0]:
                entries[row["id"]] = demo(output, row, (score, observed, baseline, coupled),
                                          trial, detail, improved, not midi_only)
        print(f"Completed {row['id']}", flush=True)

    if not trials:
        raise ValueError("The benchmark needs at least one held-out work")
    report = {
        "schema": "gnn-domain-music/coupled-heldout-v1", "runtime": runtime, "profile": PROTOCOL,
        "holdout": not development, "provenance": provenance, "seeds": list(seeds),
        "published_baseline_revision": PUBLISHED_BASELINE, "model_sha256": specification_hashes,
        "demo_seed": seeds[0], "native_cases": chains, "trials": trials,
        "summary": aggregate(trials),
        "per_work": {row["id"]: aggregate([trial for trial in trials if trial["work"] == row["id"]])
                     for row in provenance["works"]},
        "demos": entries,
        "scoring": {
            "protocol": "Source changes stay hidden for two-quarter windows shifted by ±¼ or ±½ quarter. The same partial lane and clock masks feed both models. A modality with no registered changes remains visible.",
            "notes": "Attack and active precision, recall, F1 on masked grid cells. Onset timing is measured only for uniquely paired attacks in the same masked grid cell.",
            "tempo": "BPM MAE on masked sample frames. Source transition recovery requires both endpoint rates, within one quarter of the target. Significant introduced jumps are unmatched against the full reference tempo map (≥5 BPM; one-to-one matching).",
            "pooling": "Micro-aggregated on fixed excerpts across seeds. Seeds reuse the same source performances.",
        },
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        from coupled_midi.listen import write_page
        write_page(output / "listen.html", list(entries.values()))
    print(f"{len(trials)} matched trials; {chains['baseline']} baseline and {chains['coupled']} coupled native chains")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=BASELINE / "heldout")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--development", action="store_true", help="Permit reuse of development files; marks the report")
    args = parser.parse_args()
    run(args.output, args.seeds, args.corpus, args.models, args.midi_only, args.development)


if __name__ == "__main__":
    main()
