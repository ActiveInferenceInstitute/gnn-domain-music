"""Repair explicitly marked gaps in a synchronous, pitched Standard MIDI File."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audition import write_listening_page, write_wav
    from .engine import finish, infer_batch, load_models, prepare_observed
    from .score import read_score, write_score
else:
    from audition import write_listening_page, write_wav
    from engine import finish, infer_batch, load_models, prepare_observed
    from score import read_score, write_score


def intersect_note(note, start, stop):
    first, last = max(note.start, start), min(note.stop, stop)
    return replace(note, start=first, stop=last) if first < last else None


def merged_intervals(intervals):
    gaps = []
    for a, b in sorted(intervals):
        if gaps and a <= gaps[-1][1]:
            gaps[-1] = (gaps[-1][0], max(gaps[-1][1], b))
        else:
            gaps.append((a, b))
    return gaps


def splice_note_gaps(source, estimate, intervals):
    """Keep original events outside the exact gaps and fill only their interiors."""
    if not intervals:
        return replace(estimate, notes=source.notes)
    gaps = merged_intervals(intervals)
    visible = []
    last = 0
    for a, b in gaps:
        visible.append((last, a))
        last = b
    visible.append((last, source.end))

    fragments = []
    for notes, ranges in ((source.notes, visible), (estimate.notes, gaps)):
        for note in notes:
            for a, b in ranges:
                fragment = intersect_note(note, a, b)
                if fragment is not None:
                    fragments.append(fragment)
    fragments.sort(key=lambda n: (n.start, n.track, n.channel, n.pitch, n.stop))
    return replace(estimate, notes=tuple(fragments))


def splice_clock_gaps(source, estimate, intervals):
    """Retain source clock events outside gaps and sampled repairs inside gaps."""
    if not intervals:
        return source
    gaps = merged_intervals(intervals)

    def inside(tick):
        return any(a <= tick < b for a, b in gaps)

    merged = {e.tick: e for e in source if not inside(e.tick)}
    merged.update((e.tick, e) for e in estimate if inside(e.tick))
    for begin, end in gaps:
        previous_estimate = max((e for e in estimate if e.tick <= begin), key=lambda e: e.tick)
        next_source = max((e for e in source if e.tick <= end), key=lambda e: e.tick)
        merged.setdefault(begin, replace(previous_estimate, tick=begin))
        merged.setdefault(end, replace(next_source, tick=end))
    entries = []
    for event in sorted(merged.values(), key=lambda e: e.tick):
        if not entries or replace(entries[-1], tick=event.tick) != event:
            entries.append(event)
    return tuple(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("gaps", type=Path, help="JSON mapping notes, tempo or meter to [start, stop) tick pairs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--midi-only", action="store_true")
    model_choice = parser.add_mutually_exclusive_group()
    model_choice.add_argument("--coupled", action="store_true", help="Use the published coupled models")
    model_choice.add_argument("--refined", action="store_true", help="Use duration-aware notes and re-entry-aware tempo")
    model_choice.add_argument("--guarded", action="store_true", help="Use the conservative onset and sustain-anchor policy")
    model_choice.add_argument("--capped", action="store_true", help="Restrict masked attacks to published onset candidates")
    args = parser.parse_args()

    source = read_score(args.input)
    gap_bytes = args.gaps.read_bytes()
    gap_map = json.loads(gap_bytes)
    specs = load_models(args.models)
    case = prepare_observed(source, specs, gap_map)
    native = infer_batch(case.models)
    observed, recovered, evidence = finish(case, native["results"])
    if args.coupled or args.refined or args.guarded or args.capped:
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from coupled_midi.model import finish_pair, load_coupled_models, prepare_pair

        paired_specs = load_coupled_models(baseline_specs=specs)
        candidate = prepare_pair(case, native["results"], paired_specs)
        paired_native = infer_batch(candidate.models)
        if native["runtime"] != paired_native["runtime"]:
            raise ValueError("RxInfer runtime changed between coupled stages")
        observed, recovered, evidence = finish_pair(candidate, paired_native["results"])
        if args.refined or args.guarded or args.capped:
            if args.capped:
                from coupled_midi.capped import finish_capped as final_decision
                from coupled_midi.capped import load_capped_models as load_final
                from coupled_midi.capped import prepare_capped as prepare_final
            elif args.guarded:
                from coupled_midi.guarded import finish_guarded as final_decision
                from coupled_midi.guarded import load_guarded_models as load_final
                from coupled_midi.guarded import prepare_guarded as prepare_final
            else:
                from coupled_midi.refined import finish_refined as final_decision
                from coupled_midi.refined import load_refined_models as load_final
                from coupled_midi.refined import prepare_refined as prepare_final

            updated = prepare_final(case, native["results"], candidate, paired_native["results"], load_final())
            refined_native = infer_batch(updated.models)
            if native["runtime"] != refined_native["runtime"]:
                raise ValueError("RxInfer runtime changed during refined inference")
            observed, recovered, evidence = final_decision(updated, refined_native["results"])
    # The degraded take discards input note fragments inside explicit gaps.
    observed = splice_note_gaps(source, replace(observed, notes=()), gap_map.get("notes", []))
    recovered = splice_note_gaps(source, recovered, gap_map.get("notes", []))

    def splice_clock(take):
        return replace(take, tempos=splice_clock_gaps(source.tempos, take.tempos, gap_map.get("tempo", [])),
                       meters=splice_clock_gaps(source.meters, take.meters, gap_map.get("meter", [])))

    observed, recovered = splice_clock(observed), splice_clock(recovered)
    for part in ("note", "tempo", "meter"):
        evidence[part].pop("truth", None)
    evidence["note"]["representation"] = "Analysis grid before exact-tick splicing of preserved source notes."
    # There is no hidden reference for user-submitted MIDI.
    evidence["tempo"].pop("source_events", None)
    evidence["meter"].pop("source_events", None)
    args.output.mkdir(parents=True, exist_ok=True)
    variants = {}
    for name, score in (("original", source), ("observed", observed), ("recovered", recovered)):
        midi = args.output / f"{name}.mid"
        write_score(midi, score)
        variant = {"midi": midi.name}
        if not args.midi_only:
            wav = args.output / f"{name}.wav"
            write_wav(wav, score)
            variant["audio"] = wav.name
        variants[name] = variant
    if not args.midi_only:
        write_listening_page(args.output / "listen.html", [{
            "title": args.input.stem, "attribution": "User-provided Standard MIDI File", "variants": variants,
        }])
    receipt = {
        "schema": "gnn-domain-music/midi-repair-v1",
        "midi_sha256": sha256(args.input.read_bytes()).hexdigest(),
        "gap_sha256": sha256(gap_bytes).hexdigest(),
        "models": {name: spec["sha256"] for name, spec in specs.items()},
        "coupled": args.coupled or args.refined or args.guarded or args.capped,
        "refined": args.refined or args.guarded or args.capped,
        "guarded": args.guarded, "capped": args.capped,
        "runtime": native["runtime"], "evidence": evidence,
    }
    (args.output / "repair.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(f"Recovered MIDI: {args.output / 'recovered.mid'}")


if __name__ == "__main__":
    main()
