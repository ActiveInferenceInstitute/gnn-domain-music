"""Verify live boundary recovery on independently registered stable-meter excerpts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from coupled_midi.benchmark import BASELINE, HERE
from coupled_midi.refined_benchmark import require_fresh, verify_freeze
from coupled_midi.tempo_recovery_benchmark import input_paths, recovery_freeze, run
from real_midi.study import parse_seeds, save_json

DEFAULT_CORPUS = BASELINE / "recovery_challenge"
DEFAULT_PROTOCOL = HERE / "tempo-edge-protocol.json"


def edge_freeze(path, corpus, works, model_directory, seeds):
    previously_exposed = json.loads((BASELINE / "gate_challenge" / "provenance.json").read_bytes())["works"]
    require_fresh(works, previously_exposed)
    recovery_freeze(path, input_paths(model_directory), corpus, works, seeds)
    return verify_freeze(path, [Path(__file__)], seeds)


def verify_boundary_evidence(report):
    """Accept only a changed native graph with both structural and posterior evidence."""
    active = [
        trial for trial in report["trials"]
        if trial["activation"]["novel_to_gate"]
        and trial["activation"]["recovery_native_tempo_graphs"] == 1
        and trial["activation"]["terminal_frames_in_recovery_packet"]
        and trial["activation"]["maximum_recovery_posterior_delta_vs_gate"] > 1e-8
    ]
    if not active:
        raise ValueError("Edge challenge did not exercise a new native terminal-censor posterior")
    return {
        "active_trials": len(active), "total_trials": len(report["trials"]),
        "works": sorted({trial["work"] for trial in active}),
        "trials": [{"work": trial["work"], "seed": trial["seed"], **trial["activation"]} for trial in active],
    }


def challenge(output, corpus, models, seeds, protocol, only_work, midi_only):
    if len(seeds) < 2:
        raise ValueError("The held-out edge challenge requires at least two frozen seeds")
    provenance = json.loads((corpus / "provenance.json").read_bytes())
    works = [row for row in provenance["works"] if only_work is None or row["id"] == only_work]
    if not works:
        raise ValueError("No registered edge challenge work matched the selection")
    freeze = edge_freeze(protocol, corpus, works, models, seeds)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Scores and audio are staged privately until we know that the separately
    # registered edge criterion fired. The shared evaluator's meter challenge
    # criterion is disabled, since it describes a different scientific test.
    with TemporaryDirectory(prefix=".tempo-edge-", dir=output.parent) as temporary:
        staged = Path(temporary) / "results"
        run(staged, corpus, models, seeds, protocol, True, only_work, midi_only)
        report_path = staged / "benchmark.json"
        report = json.loads(report_path.read_bytes())
        active = verify_boundary_evidence(report)
        report["schema"] = "gnn-domain-music/tempo-edge-challenge-v1"
        report["holdout"] = True
        report["freeze"] = freeze
        report["edge_activation"] = active
        save_json(report_path, report)
        staged.rename(output)
    print(f"Verified boundary activation in {active['active_trials']}/{active['total_trials']} held-out trials")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--only-work")
    parser.add_argument("--midi-only", action="store_true")
    args = parser.parse_args()
    challenge(args.output, args.corpus, args.models, args.seeds, args.freeze, args.only_work, args.midi_only)


if __name__ == "__main__":
    main()
