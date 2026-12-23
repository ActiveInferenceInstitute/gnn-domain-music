"""Benchmark masked recovery on rights-pinned excerpts of real polyphonic MIDI."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

if __package__:
    from .audition import write_listening_page, write_wav
    from .score import excerpt, read_score, write_score
else:
    from audition import write_listening_page, write_wav
    from score import excerpt, read_score, write_score

HERE = Path(__file__).resolve().parent
PROFILES = ("dropout", "change_gap")
TAKES = ("original", "observed", "recovered")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def binary_counts(truth, estimate, predicate):
    actual, predicted = predicate(truth), predicate(estimate)
    return (int(actual and predicted), int(not actual and predicted), int(actual and not predicted))


def detection_summary(counts):
    tp, fp, fn = counts
    return {
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def note_scores(detail, key):
    scores = {}
    checked = 0
    for kind, predicate in (("attack", lambda state: state == 1), ("active", lambda state: bool(state))):
        counts = [0, 0, 0]
        for lane, truth in detail["truth"].items():
            observed = detail["observed"][lane]
            estimate = detail.get("baseline", detail[key])[lane] if key == "observed" else detail[key][lane]
            for expected, cue, state in zip(truth, observed, estimate, strict=True):
                if cue is None:
                    counts = [a + b for a, b in zip(counts, binary_counts(expected, state, predicate), strict=True)]
        scores[kind] = detection_summary(counts)
    for observed in detail["observed"].values():
        checked += observed.count(None)
    return {"masked_cells": checked, **scores}


def bpm(us_per_quarter):
    return 60_000_000 / us_per_quarter


def same_meter(left, right):
    return tuple(left) == tuple(right)


def map_scores(detail, kind, key):
    pairs = [(a, b) for a, b, visible in zip(detail["truth"], detail[key], detail["visible"], strict=True)
             if not visible]
    if kind == "tempo":
        total = sum(abs(bpm(a) - bpm(b)) for a, b in pairs)
        return {"masked_frames": len(pairs), "absolute_error_bpm_sum": total,
                "mae_bpm": ratio(total, len(pairs))}
    correct = sum(same_meter(a, b) for a, b in pairs)
    return {"masked_frames": len(pairs), "correct": correct, "accuracy": ratio(correct, len(pairs))}


def target_recovery(detail, kind, key, targets, ppq):
    """Match an isolated target change to a compatible estimate in ±1 quarter.

    Tempo needs a transition between rates compatible with both sides, each
    within 5 BPM or half the true jump. Meter needs the exact pair.
    """
    output = []
    ticks = detail["ticks"]
    source = detail.get("source_events", list(zip(ticks, detail["truth"], strict=True)))
    estimated = detail.get(f"{key}_events", list(zip(ticks, detail[key], strict=True)))
    by_tick = {tick: index for index, (tick, _) in enumerate(source)}
    for target in targets:
        index = by_tick.get(target, 0)
        if not index:
            continue
        old, new = source[index - 1][1], source[index][1]
        grid_index = max(0, bisect_right(ticks, target) - 1)
        if kind == "tempo":
            jump = abs(bpm(old) - bpm(new))
            if jump == 0:
                continue
            tolerance = min(5.0, jump * 0.49)

            def matches(a, b):
                return abs(bpm(a) - bpm(old)) <= tolerance and abs(bpm(b) - bpm(new)) <= tolerance
        else:
            if same_meter(old, new):
                continue

            def matches(a, b):
                return same_meter(a, old) and same_meter(b, new)

        candidates = [
            estimated[i][0] for i in range(1, len(estimated))
            if abs(estimated[i][0] - target) <= ppq and matches(estimated[i - 1][1], estimated[i][1])
        ]
        nearest = min(candidates, key=lambda tick: (abs(tick - target), tick), default=None)
        output.append({"reference_tick": target, "reference_grid_tick": ticks[grid_index],
                       "masked_at_change": not detail["visible"][grid_index],
                       "from": old, "to": new,
                       "matched_tick": nearest, "error_ticks": None if nearest is None else nearest - target})
    return output


def onset_timing(reference, estimate, detail):
    """Exact tick error for uniquely paired masked attacks in one grid cell."""
    steps = detail["step_per_quarter"]
    cues = detail["observed"]

    def onset_keys(score):
        candidates = defaultdict(list)
        for note in score.notes:
            lane = f"{note.track}:{note.channel}:{note.pitch}"
            if lane not in cues:
                continue
            mask = cues[lane]
            index = min(len(mask) - 1, round(note.start * steps / score.ppq))
            if mask[index] is None:
                candidates[lane, index].append(note.start)
        return candidates

    known = onset_keys(reference)
    actual = onset_keys(estimate)
    errors = [
        abs(items[0] - actual[key][0]) for key, items in known.items()
        if len(items) == 1 and len(actual.get(key, ())) == 1
    ]
    return {"reference_attacks": sum(map(len, known.values())), "unique_matched_attacks": len(errors),
            "absolute_error_ticks_sum": sum(errors), "mae_ticks": ratio(sum(errors), len(errors)),
            "max_error_ticks": max(errors, default=None), "ppq": reference.ppq}


def metrics(detail, targets, ppq):
    return {
        key: {
            "notes": note_scores(detail["note"], key),
            **{kind: {**map_scores(detail[kind], kind, key),
                      "target_changes": target_recovery(detail[kind], kind, key, targets[kind], ppq)}
               for kind in ("tempo", "meter")},
        }
        for key in ("observed", "recovered")
    }


def pooled(trials, key):
    measures = [trial["metrics"][key] for trial in trials]
    notes = {"masked_cells": sum(item["notes"]["masked_cells"] for item in measures)}
    for kind in ("attack", "active"):
        notes[kind] = detection_summary([
            sum(item["notes"][kind][field] for item in measures)
            for field in ("true_positive", "false_positive", "false_negative")
        ])
    tempos = sum(item["tempo"]["masked_frames"] for item in measures)
    meters = sum(item["meter"]["masked_frames"] for item in measures)
    absolute = sum(item["tempo"]["absolute_error_bpm_sum"] for item in measures)
    correct = sum(item["meter"]["correct"] for item in measures)
    result = {
        "notes": notes,
        "tempo": {"masked_frames": tempos, "mae_bpm": ratio(absolute, tempos)},
        "meter": {"masked_frames": meters, "accuracy": ratio(correct, meters)},
    }
    for kind in ("tempo", "meter"):
        changes = list(chain.from_iterable(item[kind]["target_changes"] for item in measures))
        masked = [change for change in changes if change["masked_at_change"]]
        result[kind]["change_targets"] = len(changes)
        result[kind]["change_targets_matched"] = sum(change["matched_tick"] is not None for change in changes)
        result[kind]["masked_change_targets"] = len(masked)
        result[kind]["masked_change_targets_matched"] = sum(change["matched_tick"] is not None for change in masked)
    return result


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_work(corpus, row):
    path = corpus / row["file"]
    if path.name != row["file"] or sha(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
        raise ValueError(f"Corpus identity mismatch for {row['id']}")
    score = read_score(path)
    if score.ppq != row["ppq"]:
        raise ValueError(f"Unexpected PPQ for {row['id']}")
    start, stop = row["excerpt"]
    selected = excerpt(score, start, stop)
    targets = {kind: [tick - start for tick in row["change_ticks"][kind]] for kind in ("tempo", "meter")}
    for kind, map_ in (("tempo", selected.tempos), ("meter", selected.meters)):
        if any(not 0 < target < selected.end or target not in {item.tick for item in map_}
               for target in targets[kind]):
            raise ValueError(f"Unknown pinned {kind} target in {row['id']}")
    return selected, targets


def demo(output, row, score, observed, recovered, mask_detail, render_audio):
    folder = output / row["id"]
    folder.mkdir(parents=True, exist_ok=True)
    variants = {}
    assets = {}
    for key, take in zip(TAKES, (score, observed, recovered), strict=True):
        midi = folder / f"{key}.mid"
        write_score(midi, take)
        record = {"midi": midi.relative_to(output).as_posix()}
        assets[key] = {"midi_sha256": sha(midi), "notes": len(take.notes), "tempo_events": len(take.tempos),
                       "meter_events": len(take.meters)}
        if render_audio:
            wave = folder / f"{key}.wav"
            write_wav(wave, take)
            record["audio"] = wave.relative_to(output).as_posix()
            assets[key]["wav_sha256"] = sha(wave)
        variants[key] = record
    save_json(folder / "trace.json", mask_detail)
    return {
        "title": row["title"], "attribution": f"{row['composer']} · {row['edition']} · Mutopia public domain",
        "source_url": row["source_page"], "variants": variants, "assets": assets,
    }


def run(output, seeds, corpus, models, midi_only=False):
    if __package__:
        from .engine import finish, infer_batch, load_models, prepare
    else:
        from engine import finish, infer_batch, load_models, prepare

    provenance = json.loads((corpus / "provenance.json").read_bytes())
    specs = load_models(models)
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    entries = {}
    runtime = None
    native_cases = 0
    for row in provenance["works"]:
        score, targets = load_work(corpus, row)
        for profile in PROFILES:
            # A per-work, per-profile subprocess bounds the factor-graph and
            # decoded JSON footprint even if the requested seed set grows.
            cases = [prepare(score, specs, targets, profile, seed) for seed in seeds]
            payload = list(chain.from_iterable(case.models for case in cases))
            result = infer_batch(payload)
            if runtime is not None and runtime != result["runtime"]:
                raise ValueError("Native runtime changed during the study")
            runtime = result["runtime"]
            native_cases += len(payload)
            native = result["results"]
            if len(native) != len(payload):
                raise ValueError("Native result count differs from the submitted models")
            cursor = 0
            for seed, case in zip(seeds, cases, strict=True):
                stop = cursor + len(case.models)
                observed, recovered, detail = finish(case, native[cursor:stop])
                cursor = stop
                trial = {
                    "work": row["id"], "profile": profile, "seed": seed,
                    "max_error_vs_reference": detail["native_max_error"],
                    "metrics": metrics(detail, targets, score.ppq),
                }
                for label, take in (("observed", observed), ("recovered", recovered)):
                    trial["metrics"][label]["onset_timing"] = onset_timing(score, take, detail["note"])
                trials.append(trial)
                if profile == "change_gap" and seed == (11 if 11 in seeds else seeds[0]):
                    entries[row["id"]] = demo(output, row, score, observed, recovered, detail, not midi_only)
    report = {
        "schema": "gnn-domain-music/public-midi-recovery-v1", "runtime": runtime,
        "provenance": provenance, "seeds": list(seeds), "profiles": list(PROFILES),
        "native_cases": native_cases, "trials": trials,
        "demo_seed": 11 if 11 in seeds else seeds[0], "demo_profile": "change_gap", "demos": entries,
        "scoring": {
            "notes": "Per-lane attack and active precision, recall and F1 on masked grid cells only.",
            "onset_timing": "Exact source tick error for uniquely paired masked onsets in the same note-grid cell. Unmatched attacks are reported separately.",
            "tempo": "Mean absolute BPM error on masked tempo frames.",
            "meter": "Exact categorical accuracy on masked meter frames.",
            "changes": "Pinned source changes, matched within one quarter using both old and new rates or meters.",
            "pooling": "Micro-aggregated cell counts across fixed excerpts and mask seeds. Seeds repeat the same performances.",
            "scope": "Public-domain symbolic MIDI and synthetic missingness in fixed excerpts. Score grid measures exclude raw expressive deviations within a grid cell.",
        },
        "summary": {profile: {
            key: pooled([trial for trial in trials if trial["profile"] == profile], key)
            for key in ("observed", "recovered")
        } for profile in PROFILES},
    }
    save_json(output / "benchmark.json", report)
    if not midi_only:
        write_listening_page(output / "listen.html", list(entries.values()))
    label = "MIDI comparisons" if midi_only else "MIDI and audio comparisons"
    print(f"{len(trials)} matched trials, {native_cases} native chains, {len(entries)} {label}")


def parse_seeds(text):
    try:
        seeds = tuple(int(item) for item in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer seeds") from exc
    if not 1 <= len(seeds) <= 8 or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**31 for seed in seeds):
        raise argparse.ArgumentTypeError("Expected 1–8 distinct nonnegative 32-bit seeds")
    return seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--corpus", type=Path, default=HERE / "corpus")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--midi-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.corpus, args.models, args.midi_only)


if __name__ == "__main__":
    main()
