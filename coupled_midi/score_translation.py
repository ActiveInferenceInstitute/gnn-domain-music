"""Project the exact MIDI excerpt and its frozen evidence mask into the dashboard."""
import json
from pathlib import Path

from real_midi.engine import Grid
from real_midi.score import read_score
from real_midi.study import save_json


def score_trace(score, detail, matrices, score_cue=None):
    note = detail["note"]
    note_grid = Grid(score.ppq, score.end, note["step_per_quarter"])
    tempo, meter = detail["tempo"], detail["meter"]
    ticks = matrices["ticks"]
    pulse_grid = Grid(score.ppq, score.end, 2)
    if ticks != [pulse_grid.tick(i) for i in range(pulse_grid.size)]:
        raise ValueError("Score and native pulse grids differ")
    ratio, remainder = divmod(note_grid.steps, pulse_grid.steps)
    if remainder:
        raise ValueError("Note and tempo grids are incompatible")

    fragments = []
    for event in score.notes:
        lane = note["observed"].get(f"{event.track}:{event.channel}:{event.pitch}")
        if lane is None:
            continue
        start_frame = min(note_grid.size - 1, round(event.start * note_grid.steps / score.ppq))
        edges = [event.start]
        mask = [lane[start_frame] is not None]
        for frame in range(start_frame + 1, len(lane)):
            tick = note_grid.tick(frame)
            if tick >= event.stop:
                break
            visible = lane[frame] is not None
            if tick > edges[-1] and visible != mask[-1]:
                edges.append(tick)
                mask.append(visible)
        edges.append(event.stop)
        for start, stop, visible in zip(edges[:-1], edges[1:], mask, strict=True):
            fragments.append({"tick": start, "end_tick": stop, "pitch": event.pitch,
                              "visible": visible, "velocity": event.velocity, "channel": event.channel})

    def visible(clock, tick):
        return clock["visible"][pulse_grid.first_sample_at_or_after(tick)]

    pulses = []
    for i, tick in enumerate(ticks):
        window = slice(i * ratio, (i + 1) * ratio)
        observed = {name: lane[window] for name, lane in note["observed"].items()}
        cells = [value for lane in observed.values() for value in lane]
        note_cells = [{"lane": name, "values": values} for name, values in observed.items()
                      if any(value in (1, 2) for value in values + note["truth"][name][window])]
        n, d = meter["truth"][i]
        meter_label = f"MIDI {n}/{d}" if meter["visible"][i] else "MIDI meter masked"
        label = f"{cells.count(1)} attack · {cells.count(2)} sustain · {cells.count(None)} masked note cells"
        if score_cue and score_cue["frame"] == i:
            label += f' · score-source playback cue {score_cue["bpm"]} BPM'
        pulses.append({"tick": tick, "observed_rate_bpm": 60_000_000 / tempo["truth"][i]
                       if tempo["visible"][i] else None, "phase_label": meter_label, "cue_label": label,
                       "note_cells": note_cells})
    return {
        "ppq": score.ppq, "end_tick": score.end, "notes": fragments,
        "tempo_events": [{"tick": event.tick, "bpm": 60_000_000 / event.us_per_quarter,
                          "visible": visible(tempo, event.tick)} for event in score.tempos],
        "meter_events": [{"tick": event.tick, "numerator": event.numerator,
                          "denominator": event.denominator, "visible": visible(meter, event.tick)}
                         for event in score.meters],
        "pulse_evidence": pulses,
    }


def add_score_trace(directory, work_id, entry, work):
    directory = Path(directory)
    details = json.loads((directory / work_id / "trace.json").read_bytes())
    original = read_score(directory / entry["variants"]["original"]["midi"])
    matrices = json.loads((directory / entry["matrix_trace"]).read_bytes())
    path = Path(work_id) / "score_trace.json"
    save_json(directory / path, score_trace(original, details["anchor"], matrices,
                                            details.get("score_cue")))
    return entry | {"score_trace": path.as_posix(),
                    "engraving_url": work.get("engraving_url"),
                    "source_score_url": work.get("source_score_url")}


def main():
    import argparse
    from coupled_midi.matrix_dashboard import write_dashboard

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Anchor benchmark output with rendered audio")
    directory = parser.parse_args().directory
    record = json.loads((directory / "benchmark.json").read_bytes())
    works = {row["id"]: row for row in record["provenance"]["works"]}
    entries = [add_score_trace(directory, work_id, entry, works[work_id])
               for work_id, entry in record["demos"].items()]
    write_dashboard(directory / "score-dashboard.html", entries)


if __name__ == "__main__":
    main()
