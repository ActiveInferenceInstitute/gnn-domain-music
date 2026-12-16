"""Generate or check the synthetic ensemble timing experiment."""

import argparse
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.gnn_ensemble_music.binding import ROOT, check_model
from src.gnn_ensemble_music.clock import json_bytes, load_config
from src.gnn_ensemble_music.simulation import run


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json_bytes(value))
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-model", action="store_true")
    parser.add_argument("--without-cues", action="store_true", help="Mask cue symbols only")
    args = parser.parse_args()
    digest = check_model()
    if args.check_model:
        print(f"Matched executable domain binding {digest}")
        return
    if args.config is None or args.seed is None or args.output is None:
        parser.error("--config, --seed and --output are required for playback")
    public, evaluator = run(load_config(args.config), args.seed, not args.without_cues)
    public["model_sha256"] = evaluator["model_sha256"] = digest
    evaluator["public_sha256"] = sha256(json_bytes(public)).hexdigest()
    code_revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    tracked = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        text=True,
    ).strip()
    execution = {"revision": code_revision, "tracked_changes": bool(tracked)}
    output = args.output
    truth = output.with_name(f"{output.stem}.evaluator.json")
    write(truth, evaluator | {"execution": execution})
    write(output, public | {"execution": execution})
    print(f"Wrote {output} and {truth}")


if __name__ == "__main__":
    main()
