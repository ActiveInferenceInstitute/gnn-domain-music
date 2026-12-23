"""Reproduce the prospective single-anchor enrollment without inference."""

import json
from hashlib import sha256
from math import log
from pathlib import Path

from coupled_midi.benchmark import mask_centers, verify_mask
from coupled_midi.model import load_coupled_models, masked_intervals
from real_midi.engine import load_models, prepare
from real_midi.study import load_work

HERE = Path(__file__).resolve().parent
SEEDS = (11, 29, 47)
MINIMUM_LOG_SPAN = 0.24


def terminal_cue(case, begin, end, spec, start):
    pulse = case.pulse
    row = {
        "gap_ticks": [start + pulse.tick(begin), start + pulse.tick(end)],
        "pulses_after_gap": pulse.size - end,
        "eligible": False,
    }
    if end >= pulse.size:
        return row | {"status": "no right tempo cue"}
    if end != pulse.size - 1:
        return row | {"status": "gap does not end at last pulse"}
    visible = case.tempo["visible"]
    if begin < 2 or not all(visible[i] for i in (begin - 2, begin - 1, end)):
        return row | {"status": "short available tempo support"}
    anchors = [case.tempo["truth"][i] for i in (begin - 2, begin - 1, end)]
    left0, left1, right = anchors
    row["tempo_anchors_us_per_quarter"] = anchors
    if abs(log(left0 / left1)) > spec["anchor_stability_log_tolerance"]:
        return row | {"status": "inconsistent left tempo anchors"}
    if abs(log(left1 / right)) < MINIMUM_LOG_SPAN:
        return row | {"status": "tempo step below threshold"}
    meter = case.meter
    left = [i for i in range(begin - 1, -1, -1) if meter["visible"][i]][:2]
    if len(left) < 2 or not meter["visible"][end]:
        return row | {"status": "short available meter support"}
    signatures = [meter["truth"][i] for i in (*left, end)]
    if len(set(signatures)) != 1:
        return row | {"status": "meter anchors disagree"}
    return row | {"status": "eligible", "eligible": True, "meter": signatures[0]}


def receipt():
    provenance = (HERE / "provenance.json").read_bytes()
    baseline = load_models(HERE.parent / "models")
    spec = load_coupled_models(baseline_specs=baseline)["tempo_boundary"]
    cases = []
    for row in json.loads(provenance)["works"]:
        score, targets = load_work(HERE, row)
        start, _ = row["excerpt"]
        for seed in SEEDS:
            centers = mask_centers(score, targets, seed)
            case = prepare(score, baseline, centers, "change_gap", seed)
            verify_mask(case, targets)
            runs = [terminal_cue(case, a, b, spec, start) for a, b in masked_intervals(case.tempo["visible"])]
            cases.append({"work": row["id"], "seed": seed, "runs": runs})
    count = sum(row["eligible"] for case in cases for row in case["runs"])
    if not count:
        raise ValueError("No prospectively eligible terminal anchor in registration")
    return {
        "schema": "gnn-domain-music/single-anchor-activation-v1",
        "corpus_sha256": sha256(provenance).hexdigest(),
        "gnn_sha256": {"tempo_boundary": spec["sha256"]},
        "seeds": list(SEEDS),
        "profile": "asymmetric-change-gap-v1",
        "minimum_log_span": MINIMUM_LOG_SPAN,
        "eligible_runs": count,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(receipt(), indent=2, allow_nan=False))
