"""Check the domain declaration using the same pinned reader as the v1 control."""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
RECORD = BASE / "models/domain-reader.json"


def fingerprint(source: Path) -> str:
    return hashlib.sha256(source.read_bytes()).hexdigest()


def compile_model(upstream: Path, source: Path) -> dict:
    """Materialize only the reviewed parser subset. Do not import an upstream environment."""
    lock = json.loads((BASE / "models/binding.json").read_text())
    with tempfile.TemporaryDirectory() as folder:
        for name, digest in lock["reader_files"].items():
            src = Path(name)
            if src.is_absolute() or ".." in src.parts or src.parts[0] != "gnn":
                raise ValueError(name)
            file = upstream / "src" / src
            if fingerprint(file) != digest:
                raise ValueError(f"Unexpected reader digest for {name}")
            copy = Path(folder) / src
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(file.read_bytes())
        sys.path.insert(0, folder)
        from gnn.parsers.markdown_parser import MarkdownGNNParser

        parsed = MarkdownGNNParser().parse_file(source)
        if not parsed.success or parsed.errors or parsed.warnings:
            raise ValueError((parsed.errors, parsed.warnings))
        model = parsed.model
        axes = {v.name: v.dimensions for v in model.variables}
        if not axes or not model.connections or len(axes) != len(model.variables):
            raise ValueError("No explicit graph or duplicated variable")
        return {
            "file": source.relative_to(BASE).as_posix(),
            "source_sha256": fingerprint(source),
            "model": model.model_name,
            "reader_commit": lock["commit"],
            "axes": axes,
            "parameter_names": [p.name for p in model.parameters],
            "edge_count": len(model.connections),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument(
        "--record",
        action="store_true",
        help="Regenerate only after reviewing a specification change",
    )
    args = parser.parse_args()
    sources = [
        p
        for p in sorted((BASE / "models").rglob("*.gnn.md"))
        if p.name not in {"reference.gnn.md", "acquisition.gnn.md", "v2.gnn.md"}
    ]
    if not sources:
        raise ValueError("Domain source missing")
    data = [compile_model(args.reader, p) for p in sources]
    if args.record:
        RECORD.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    if json.loads(RECORD.read_text()) != data:
        raise ValueError("Domain parse changed")
    extra = compile_model(args.reader, BASE / "models/acquisition.gnn.md")
    record = BASE / "models/acquisition-reader.json"
    if args.record:
        record.write_text(json.dumps(extra, indent=2, sort_keys=True) + "\n")
    if json.loads(record.read_bytes()) != extra:
        raise ValueError("Optional sensing declaration changed")
    print("Verified optional sensing graph")
    print("Verified domain graph declarations:", len(data))


if __name__ == "__main__":
    main()
