"""Template data registration shared across standalone consumers."""

from pathlib import Path
import json
from .evidence import fingerprint


def register(root, paths):
    data = {}
    for name in [*paths, "evidence/inference.json", "evidence/validation-summary.json",
                 "evidence/diagnostics-primary.json", "evidence/diagnostics-second.json"]:
        path = root / name
        if not path.exists():
            continue
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(name)
        data[str(name)] = {"sha256": fingerprint(path), "data": json.loads(path.read_bytes())}
    return {"candidate_interpreters": [3.14, 3.15], "renderer_interpreter": 3.14, "inputs": data}


def comparisons(root):
    result = {}
    for k in ("primary", "second"):
        path = root / "evidence" / (k + ".json")
        if path.exists():
            receipt = json.loads(path.read_bytes())
            result[k] = {
                "sha256": fingerprint(path),
                "phases": {n: v["summary"] for n, v in receipt["phases"].items()},
            }
    return result
