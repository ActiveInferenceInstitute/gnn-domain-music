"""Reproducible matched-world orchestration and separate evaluator records."""

import argparse
import json
import sys
from hashlib import sha256
from .runtime import project_root
from .contracts import Design, numeric
from .evaluation import summarize
from .evidence import stable, encode, verify_package, check_binding, fingerprint


def receipt(study, root):
    return dict(
        schema="gnn-generative/2",
        spec=study.SPEC,
        methods_sha256=verify_package(root),
        gnn_sha256=check_binding(root, study.SPEC),
        implementation_sha256=fingerprint(root / "scripts/generative.py"),
        microcase=numeric(study.microcase()),
    )


def evaluate(study, root):
    design = Design.read(study.SPEC)
    summary = receipt(study, root)
    summary["phases"] = {}
    trials = []
    answers = []
    for phase in ("development", "heldout"):
        rows = []
        for seed in design.allocation(phase):
            item = study.world(seed, getattr(design, phase))
            design.validate(item)
            key = dict(seed=seed, phase=phase)
            rows.append(stable(item))
            trials.append(dict(**key, public=item["public"]))
            answers.append(dict(**key, **{k: item[k] for k in ("truth", "recovery", "scores")}))
        summary["phases"][phase] = summarize(rows, design)
    records = {"trials.jsonl": trials, "evaluator.jsonl": answers}
    out = {name: b"".join(encode(stable(row)) for row in data) for name, data in records.items()}
    summary["ledger"] = {name: sha256(raw).hexdigest() for name, raw in out.items()}
    out["generative.json"] = (
        json.dumps(stable(summary), sort_keys=True, allow_nan=False, indent=2).encode() + b"\n"
    )
    return out


def quick(study, root):
    """Verify pinned methods, exact small cases, all world keys, summaries and one replay per split."""
    design = Design.read(study.SPEC)
    saved = json.loads((root / "evidence/generative.json").read_bytes())
    for key, value in stable(receipt(study, root)).items():
        if saved[key] != value:
            raise ValueError("receipt drift " + key)
    ledgers = []
    roster = [(phase, k) for phase in ("development", "heldout") for k in design.allocation(phase)]
    for name in ("trials.jsonl", "evaluator.jsonl"):
        path = root / "evidence" / name
        if saved["ledger"][name] != fingerprint(path):
            raise ValueError(name)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if [(row["phase"], row["seed"]) for row in rows] != roster:
            raise ValueError("world assignment changed")
        ledgers.append(rows)
    for phase in ("development", "heldout"):
        seed = design.allocation(phase)[0]
        i = roster.index((phase, seed))
        replay = stable(study.world(seed, getattr(design, phase)))
        design.validate(replay)
        if replay != {
            k: v
            for row in (ledgers[0][i], ledgers[1][i])
            for k, v in row.items()
            if k not in ("phase", "seed")
        }:
            raise ValueError("replay failed " + phase)
        result = summarize([row for row in ledgers[1] if row["phase"] == phase], design)
        from math import isclose

        for section in ("scores", "recovery", "contrast"):

            def compare(x, y):
                if isinstance(x, dict):
                    return x.keys() == y.keys() and all(compare(x[k], y[k]) for k in x)
                return x == y or (
                    x is not None and y is not None and isclose(x, y, rel_tol=1e-8, abs_tol=1e-8)
                )

            if not compare(result[section], saved["phases"][phase][section]):
                raise ValueError("ledger summary " + section)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--record", action="store_true")
    options.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    from scripts import generative as study

    root = project_root()
    if args.quick:
        quick(study, root)
    else:
        for name, raw in evaluate(study, root).items():
            path = root / "evidence" / name
            if args.record:
                if not path.is_file() or path.read_bytes() != raw:
                    path.write_bytes(raw)
            elif path.read_bytes() != raw:
                raise ValueError("review generated evidence " + name)
    print("Matched study verified", study.SPEC["heldout"])


if __name__ == "__main__":
    main()
