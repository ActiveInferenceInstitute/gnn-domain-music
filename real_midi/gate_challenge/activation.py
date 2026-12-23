"""Verify prospective gate activation on registered excerpts without inference."""

import json
from hashlib import sha256
from pathlib import Path

from coupled_midi.benchmark import mask_centers, verify_mask
from coupled_midi.model import load_coupled_models, masked_intervals
from coupled_midi.refined_tempo import plateau_frames, reentry_frames
from coupled_midi.tempo_gate import load_gate_models, run_meter_status
from real_midi.engine import load_models, prepare
from real_midi.study import load_work

HERE = Path(__file__).resolve().parent
SEEDS = (11, 29, 47)


def receipt():
    provenance = (HERE / "provenance.json").read_bytes()
    baseline = load_models(HERE.parent / "models")
    boundary = load_coupled_models(baseline_specs=baseline)["tempo_boundary"]
    gate = load_gate_models()
    refined, meter_gate = (gate[name] for name in ("refined_tempo", "tempo_gate"))
    cases = []
    for row in json.loads(provenance)["works"]:
        start, _ = row["excerpt"]
        score, targets = load_work(HERE, row)
        for seed in SEEDS:
            centers = mask_centers(score, targets, seed)
            case = prepare(score, baseline, centers, "change_gap", seed)
            verify_mask(case, targets)
            witness = reentry_frames(case, refined) & plateau_frames(case, boundary)
            runs = []
            for begin, end in masked_intervals(case.tempo["visible"]):
                frames = [i for i in range(begin, min(case.pulse.size, end + 1)) if i in witness]
                if not frames:
                    continue
                status = run_meter_status(case.meter, begin, end, meter_gate)
                runs.append({
                    "status": status,
                    "witness_ticks": [start + case.pulse.tick(i) for i in frames],
                    "applied": status == "stable meter",
                })
            cases.append({"work": row["id"], "seed": seed, "active_pitch_lanes": len(case.active_lanes), "runs": runs})
    if not any(not run["applied"] for trial in cases for run in trial["runs"]):
        raise ValueError("No gate suppression on the registered corpus")
    return {
        "schema": "gnn-domain-music/gate-activation-v1",
        "corpus_sha256": sha256(provenance).hexdigest(),
        "gnn_sha256": {"tempo_boundary": boundary["sha256"], "refined_tempo": refined["sha256"],
                       "tempo_gate": meter_gate["sha256"]},
        "profile": "asymmetric-change-gap-v1",
        "seeds": list(SEEDS),
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2, allow_nan=False))
