"""Reproduce the registered interior-recovery activation without inference."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from coupled_midi.benchmark import mask_centers, verify_mask
from coupled_midi.model import load_coupled_models, masked_intervals
from coupled_midi.refined_tempo import plateau_frames, reentry_frames
from coupled_midi.tempo_gate import run_meter_status
from coupled_midi.tempo_recovery import interior_runs, load_recovery_models
from real_midi.engine import load_models, prepare
from real_midi.study import load_work

HERE = Path(__file__).resolve().parent
SEEDS = (11, 29, 47)


def cue_activation(case, published_specs, specs):
    """Reproduce the visibility-only portion of gated_packet."""
    refined = specs["refined_tempo"]
    gate = specs["tempo_gate"]
    witnessed = reentry_frames(case, refined) & plateau_frames(case, published_specs["tempo_boundary"])
    statuses = ["no tempo gap"] * case.pulse.size
    applied = set()
    for begin, end in masked_intervals(case.tempo["visible"]):
        status = run_meter_status(case.meter, begin, end, gate)
        support = range(begin, min(case.pulse.size, end + 1))
        for frame in support:
            statuses[frame] = status
        if status == "stable meter":
            applied.update(witnessed.intersection(support))
    view = SimpleNamespace(case=case, published=SimpleNamespace(specs=published_specs),
                           status=statuses, applied=applied)
    return interior_runs(view), applied


def receipt():
    provenance = (HERE / "provenance.json").read_bytes()
    baseline = load_models(HERE.parent / "models")
    published = load_coupled_models(baseline_specs=baseline)
    specs = load_recovery_models()
    cases = []
    for row in json.loads(provenance)["works"]:
        start, _ = row["excerpt"]
        score, targets = load_work(HERE, row)
        for seed in SEEDS:
            centers = mask_centers(score, targets, seed)
            case = prepare(score, baseline, centers, "change_gap", seed)
            verify_mask(case, targets)
            runs, applied = cue_activation(case, published, specs)
            rows = [{
                "masked_run": [start + case.pulse.tick(begin), start + case.pulse.tick(end)],
                "visible_left_us_per_quarter": case.tempo["truth"][begin - 1],
                "visible_right_us_per_quarter": case.tempo["truth"][end],
                "meter": list(case.meter["truth"][begin - 1]),
                "terminal_reentry": end in applied,
            } for begin, end in runs]
            cases.append({"work": row["id"], "seed": seed, "rows": rows})
    if not any(case["rows"] for case in cases):
        raise ValueError("No interior recovery activation on the registered corpus")
    hashes = {name: specs[name]["sha256"] for name in ("refined_tempo", "tempo_gate", "tempo_recovery")}
    return {
        "schema": "gnn-domain-music/recovery-activation-v1",
        "corpus_sha256": sha256(provenance).hexdigest(),
        "gnn_sha256": {"tempo_boundary": published["tempo_boundary"]["sha256"], **hashes},
        "profile": "asymmetric-change-gap-v1",
        "seeds": list(SEEDS),
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2, allow_nan=False))
