"""Check the model against an exact local checkout of the pinned GNN reader."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def compile_record(source, fields):
    from gnn.parsers.markdown_parser import MarkdownGNNParser
    result = MarkdownGNNParser().parse_file(source)
    if not result.success or result.errors or result.warnings:
        raise ValueError((result.errors, result.warnings))
    m = result.model
    params = {item.name: item.value for item in m.parameters}
    if len(params) != len(m.parameters) or set(params) != set(fields["fields"]):
        raise ValueError("Unexpected parameter set")
    return {"repository": fields["repository"], "case": fields["case"],
            "name": m.model_name, "sha256": sha256(source.read_bytes()).hexdigest(),
            "parameters": params, "shapes": {v.name: v.dimensions for v in m.variables},
            "horizon": m.time_specification.horizon, "connections": len(m.connections),
            "reader_commit": fields["commit"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gnn", type=Path, help="Generalized_Notation_Notation checkout")
    parser.add_argument("--write", action="store_true", help="Regenerate local record")
    args = parser.parse_args()
    settings = json.loads((ROOT / "models/binding.json").read_text())
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_text())
    if settings["commit"] != pin["commit"] or pin["spec_files"] != ["models/reference.gnn.md"]:
        raise ValueError("Pin drift")
    with tempfile.TemporaryDirectory() as tmp:
        # Read only the parser modules used by this control, with exact content hashes.
        for name, digest in settings["reader_files"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "gnn":
                raise ValueError(name)
            data = (args.gnn / "src" / path).read_bytes()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Reader mismatch {name}")
            target = Path(tmp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        sys.path.insert(0, tmp)
        got = compile_record(ROOT / "models/reference.gnn.md", settings)
    record = ROOT / "models/record.json"
    if args.write:
        record.write_text(json.dumps(got, sort_keys=True, indent=2) + "\n")
    if json.loads(record.read_text()) != got:
        raise ValueError("Changed source or parsed fields")
    print("Matched pinned parser and model", got["sha256"])


if __name__ == "__main__":
    main()
