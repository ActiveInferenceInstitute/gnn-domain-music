"""Portable content-addressed receipts. A digest binds bytes, not their authorship."""

from hashlib import sha256
from pathlib import Path
import json


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return (
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        + "\n"
    ).encode()


def stable(value):
    """Use 11 significant digits for comparisons across supported libm versions."""
    if isinstance(value, float):
        return float(format(value, ".11g")) or 0.0
    if isinstance(value, (list, tuple)):
        return [stable(x) for x in value]
    if isinstance(value, dict):
        out = {str(k): stable(v) for k, v in value.items()}
        if len(out) != len(value):
            raise ValueError("colliding JSON keys")
        return out
    return value


def verify_package(root):
    package = Path(__file__).resolve().parent
    lock = json.loads((root / "methods.lock.json").read_bytes())
    actual = {
        p.relative_to(package).as_posix(): fingerprint(p)
        for p in package.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if actual != lock["files"]:
        raise ValueError("shared methods differ from pinned release")
    for name, expected in lock.get("lean", {}).items():
        if fingerprint(root / "formal" / name) != expected:
            raise ValueError("formal dependency changed")
    return fingerprint(root / "methods.lock.json")


def check_binding(root, spec):
    if not (root / "reference.py").exists():
        return None
    path = "models/v2.gnn.md"
    item = json.loads((root / "evidence/integration.json").read_bytes())["files"][path]
    graph = item["graph"]
    if (
        item["sha256"] != fingerprint(root / path)
        or graph["parameters"] != spec["parameters"]
        or graph["annotations"] != spec["roles"]
        or not item["identifiers"]
        or not graph["edges"]
        or not graph["axes"]
    ):
        raise ValueError(
            (
                "GNN declaration disagrees with executable settings",
                graph["parameters"],
                spec["parameters"],
            )
        )
    return item["sha256"]
