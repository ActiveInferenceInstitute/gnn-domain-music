"""Score numeric traces using the pulse frame that carries each source change.

The v1 study and coupled replays pin the original scorer. Keep its matching
rule and raw tick errors, and use the engine's sample clock for new analyses.
"""

import json
import sys
from math import ceil

from . import study
from .study import pooled as pooled


def target_recovery(detail, kind, key, targets, ppq, *, steps_per_quarter=2):
    """Match source events as in v1 and attribute each mask to its delivery frame."""
    ticks = detail["ticks"]
    if not ticks or len(detail["visible"]) != len(ticks):
        raise ValueError("Expected a nonempty pulse grid with a mask per frame")
    if ppq <= 0 or steps_per_quarter <= 0:
        raise ValueError("Expected positive pulse clock parameters")
    if any(tick != round(i * ppq / steps_per_quarter) for i, tick in enumerate(ticks)):
        raise ValueError("Pulse ticks disagree with ppq and steps_per_quarter")

    changes = study.target_recovery(detail, kind, key, targets, ppq)
    for change in changes:
        # Grid.first_sample_at_or_after uses the unrounded pulse clock. A
        # search over the rounded display ticks alone can disagree at odd PPQ.
        frame = min(len(ticks) - 1, ceil(change["reference_tick"] * steps_per_quarter / ppq))
        change["reference_frame"] = frame
        change["reference_grid_tick"] = ticks[frame]
        change["masked_at_change"] = not detail["visible"][frame]
    return changes


def metrics(detail, targets, ppq, *, steps_per_quarter=2):
    """Return the usual per-arm fields, suitable for pooled and paired summaries."""
    results = {}
    for key in ("observed", "recovered"):
        scores = {"notes": study.note_scores(detail["note"], key)}
        for kind in ("tempo", "meter"):
            scores[kind] = study.map_scores(detail[kind], kind, key)
            scores[kind]["target_changes"] = target_recovery(
                detail[kind], kind, key, targets[kind], ppq, steps_per_quarter=steps_per_quarter
            )
        results[key] = scores
    return results


def main():
    """Read one numeric trial from stdin without opening or rendering any media."""
    trial = json.load(sys.stdin)
    scores = metrics(
        trial["detail"],
        trial["targets"],
        trial["ppq"],
        steps_per_quarter=trial.get("steps_per_quarter", 2),
    )
    report = {
        "schema": "gnn-domain-music/pulse-scoring-v2",
        "metrics": scores,
        "summary": {key: pooled([{"metrics": scores}], key) for key in scores},
    }
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
