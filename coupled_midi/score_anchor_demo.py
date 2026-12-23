"""Replay Schubert's blind terminal mask with a pinned LilyPond playback cue."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import re

from coupled_midi.benchmark import mask_centers, verify_mask
from coupled_midi.capped import finish_capped, prepare_capped
from coupled_midi.model import finish_pair, load_coupled_models, onset_features, prepare_pair, tempo_packet
from coupled_midi.tempo_anchor import load_anchor_models, terminal_anchor_runs
from coupled_midi.tempo_anchor_benchmark import BASELINE, TAKES, demo
from coupled_midi.tempo_gate import finish_gate, matrix_trace, prepare_gate
from coupled_midi.tempo_gate_benchmark import measure, verify_note_replay
from coupled_midi.tempo_recovery import decode_recovered_tempo, finish_recovery, prepare_recovery, recovery_packet
from real_midi import engine
from real_midi.score import Tempo
from real_midi.study import load_work, save_json, sha
from run import posterior_check

WORK = "schubert-d935-1"
SEED = 29
SOURCE = "https://www.mutopiaproject.org/ftp/SchubertF/D935/SchubertF-D935-1-Impromptu/SchubertF-D935-1-Impromptu"
SOURCE_SHA = "7e4de4f25eda39a9ae5caa26f4d1b012e9ab18041aba2ddab14ad0e48ad17d4f"


def terminal_playback_rate(path):
    if sha(path) != SOURCE_SHA:
        raise ValueError("Unexpected LilyPond source digest")
    # Read the final playback directive of the named MIDI-only dynamics voice.
    tail = path.read_text().split("dynMidiECom = {", 1)[1].split("}", 1)[0].rstrip()
    match = re.search(r"\\tempo\s+4=(\d+)\s+s1$", tail)
    if match is None:
        raise ValueError("Expected a quarter-note rate through the final whole-note skip")
    return int(match[1])


def fit(models):
    return engine.infer_batch(models)["results"] if models else []


def run(output):
    corpus = BASELINE / "recovery_challenge"
    work = next(row for row in json.loads((corpus / "provenance.json").read_bytes())["works"] if row["id"] == WORK)
    work |= {"engraving_url": SOURCE + "-a4.pdf", "source_score_url": SOURCE + ".ly"}
    score, targets = load_work(corpus, work)
    cue_bpm = terminal_playback_rate(corpus / (WORK + ".ly"))
    base_specs = engine.load_models(BASELINE / "models")
    specs = load_anchor_models()
    case = engine.prepare(score, base_specs, mask_centers(score, targets, SEED), "change_gap", SEED)
    verify_mask(case, targets)
    base_fit = fit(case.models)
    paired = prepare_pair(case, base_fit, load_coupled_models())
    paired_fit = fit(paired.models)
    capped = prepare_capped(case, base_fit, paired, paired_fit, specs)
    capped_fit = fit(capped.models)
    gate = prepare_gate(case, paired, paired_fit, capped, capped_fit, specs)
    gate_fit = fit(gate.models)
    recovery = prepare_recovery(case, paired, paired_fit, capped, capped_fit, gate, gate_fit, specs)
    recovery_fit = fit(recovery.models)
    observed, before, detail = finish_recovery(recovery, recovery_fit)
    prior_matrix = detail.pop("matrix_trace")

    # Provide only a terminal rate from the score source. The true change tick
    # and masked MIDI values are not inputs to the extended tempo packet.
    end = case.pulse.size - 1
    if case.tempo["visible"][end]:
        raise ValueError("Expected the original MIDI mask to withhold the terminal sample")
    cue = {"frame": end, "bpm": cue_bpm, "source": work["source_score_url"], "sha256": SOURCE_SHA}
    supplemental = case.tempo | {
        "truth": [*case.tempo["truth"][:end], round(60_000_000 / cue_bpm)],
        "visible": [*case.tempo["visible"][:end], True],
    }
    aided = replace(case, tempo=supplemental)
    span = paired.specs["tempo_boundary"]
    runs, _ = terminal_anchor_runs(aided, span, specs["tempo_anchor"])
    if len(runs) != 1:
        raise ValueError("The source cue did not satisfy the declared tempo and meter support")
    exposures, attacks = onset_features(case, case.active_lanes)
    rates, clock = tempo_packet(aided, paired.meter, exposures, attacks, span, paired.specs["tempo"])
    pair_aided = replace(paired, baseline=aided, tempo_rates=rates, models=[*paired.models[:-1], clock])
    gate_aided = replace(gate, case=aided, published=pair_aided)
    packet = recovery_packet(gate_aided, specs["refined_tempo"], recovery.spec, sorted(set(recovery.runs + runs)))
    native = engine.infer_batch([packet])
    posterior = native["results"][0]["posterior"]
    native_error = posterior_check(packet, posterior, tolerance=engine.AUDIT_TOLERANCE)
    aided_recovery = replace(recovery, tempo=packet, gate_case=gate_aided, runs=sorted(set(recovery.runs + runs)))
    estimates, changes, cuts, review = decode_recovered_tempo(aided_recovery, posterior)
    # Keep the original score mask when realizing and scoring the result.
    events = engine.realize_clock(score.tempos, case.pulse, case.tempo, estimates, Tempo,
                                  lambda event: event.us_per_quarter)
    after = replace(before, tempos=events)
    matrix_gate = replace(gate_aided, tempo=packet, applied=gate.applied - {end})
    matrix = matrix_trace(matrix_gate, posterior, changes)
    review[end] = "LilyPond playback cue · one right anchor"
    matrix.update(recovery=review, recovery_applied=[r != "unchanged decision" for r in review],
                  summary="Score-assisted terminal anchor. The final playback rate comes from the publisher’s LilyPond source. "
                          "The masked MIDI remains withheld. RxInfer estimates the interior change.")
    revised = detail | {
        "anchor": {"gnn_sha256": specs["tempo_anchor"]["sha256"], "added_runs": runs,
                   "plateau_cuts": cuts, "score_cue": cue, "native_max_error": native_error},
        "tempo": detail["tempo"] | {
            "recovered": [event.us_per_quarter for event in engine.clock_series(events, case.pulse)],
            "recovered_events": [[e.tick, e.us_per_quarter] for e in events],
        },
    }
    earlier = {"coupled": finish_pair(paired, paired_fit), "capped": finish_capped(capped, capped_fit),
               "gate": finish_gate(gate, gate_fit), "recovery": (observed, before, detail),
               "anchor": (observed, after, revised)}
    takes = (score, observed, *(earlier[method][1] for method in TAKES[2:]))
    metrics = {"observed": measure(score, observed, detail, targets, "observed")}
    metrics.update({method: measure(score, result[1], result[2], targets, "recovered")
                    for method, result in earlier.items()})
    verify_note_replay(before, after, detail, revised, metrics["recovery"], metrics["anchor"])
    trial = {"work": WORK, "seed": SEED, "metrics": metrics, "score_cue": cue}
    traces = {method: {k: v for k, v in result[2].items() if k != "matrix_trace"}
              for method, result in earlier.items()}
    matrices = {"gate": earlier["gate"][2]["matrix_trace"], "recovery": prior_matrix, "anchor": matrix}
    entry = demo(output, work, takes, trial, traces | {"score_cue": cue}, matrices, True)
    entry["title"] += " · score-assisted seed 29"
    save_json(output / "benchmark.json", {"runtime": native["runtime"], "holdout": False,
              "trial": trial, "demos": {WORK: entry}, "provenance": {"works": [work]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
