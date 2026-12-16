"""A strict study graph over four trusted local operators. No dynamic code in GNN."""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
from pathlib import Path
from .jsonio import loads

PHASES = ("development", "mechanism", "stress")


def require(v, msg):
    if not v:
        raise ValueError(msg)


def encode(v):
    return (
        json.dumps(
            v,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def canonical(x):
    if isinstance(x, float):
        return float(format(x, ".11g")) or 0.0
    if isinstance(x, (list, tuple)):
        return [canonical(t) for t in x]
    if isinstance(x, dict):
        return {str(k): canonical(v) for k, v in x.items()}
    return x


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x)


def load_operator(path):
    """Explicitly trusted local application, like running its tests."""
    spec = importlib.util.spec_from_file_location("study_components", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_graph(record):
    require(
        record["schema"] == "gnn-model-record/v1"
        and record["compliant"] is True
        and record["parse"]["success"] is True,
        "unqualified GNN record",
    )
    model = record["model"]
    names = [v["name"] for v in model["variables"]]
    roles = model["ontology"]
    require(
        len(set(names)) == len(names) == 4 and set(roles) == set(names),
        "four distinct variables required",
    )
    nodes = {v: k for k, v in roles.items()}
    require(
        set(nodes) == {"HiddenState", "Observation", "Action", "Outcome"},
        "unexpected variable roles",
    )
    hidden, obs, act, score = [
        nodes[n] for n in ("HiddenState", "Observation", "Action", "Outcome")
    ]
    edges = []
    for e in model["connections"]:
        require(
            e["type"] == "directed" and len(e["sources"]) == len(e["targets"]) == 1,
            "directed binary edges required",
        )
        edges.append((e["sources"][0], e["targets"][0]))
    require(
        sorted(edges)
        == sorted([(hidden, obs), (obs, act), (act, score), (hidden, score)]),
        "missing edge, cycle or information leak",
    )
    parameters = {p["name"]: p["value"] for p in model["parameters"]}
    require(
        len(parameters) == len(model["parameters"])
        and all(numeric(v) for v in parameters.values()),
        "invalid parameters",
    )
    return (hidden, obs, act, score), parameters


def admit(root, key):
    require(re.fullmatch("[a-z][a-z0-9_-]*", key), "invalid study key")
    folder = root / "studies" / key
    files = {
        "model": folder / "model.gnn.md",
        "record": folder / "model.record.json",
        "operator": folder / "operators.py",
        "settings": root / "settings" / (key + ".json"),
    }
    for f in [*files.values(), folder / "binding.json"]:
        require(
            f.resolve().is_relative_to(root.resolve()) and not f.is_symlink(),
            "unsafe input",
        )
    binding = loads((folder / "binding.json").read_bytes())
    require(
        binding["schema"] == "gnn-study/v1"
        and binding["key"] == key
        and binding["files"] == {k: digest(v) for k, v in files.items()},
        "stale study binding",
    )
    record = loads(files["record"].read_bytes())
    require(
        record["source"]["sha256"] == "sha256:" + binding["files"]["model"]
        and record["gnn"] == binding["reader"]
        and re.fullmatch("[0-9a-f]{40}", record["gnn"]["commit"] or ""),
        "source or reader mismatch",
    )
    nodes, base = read_graph(record)
    design = loads(files["settings"].read_bytes())
    require(set(design) == set(PHASES), "unknown scenario")
    for patch in design.values():
        require(
            isinstance(patch, dict)
            and patch.keys() <= base.keys()
            and all(numeric(v) for v in patch.values()),
            "invalid setting",
        )
    require(
        len({encode(base | patch) for patch in design.values()}) == 3,
        "duplicate scenario",
    )
    module = load_operator(files["operator"])
    s = module.SPEC
    require(
        nodes == (s["latent"], s["observation"], s["action"], "outcome")
        and base == s["parameters"]
        and design == s["settings"],
        "operator/graph disagreement",
    )
    require(
        s["baseline"] != s["proposal"] and s["direction"] in ("min", "max"),
        "ambiguous arms",
    )
    return dict(
        binding=binding,
        nodes=nodes,
        parameters=base,
        settings=design,
        engine=digest(Path(__file__)),
    ), module


def allocation(phase):
    return range(10000, 10064) if phase == "development" else range(60000, 60128)


def world(plan, module, phase, seed, override=None):
    hidden, obs, action, outcome = plan["nodes"]
    p = plan["parameters"] | plan["settings"][phase]
    if override:
        require(
            override.keys() <= p.keys() and all(numeric(v) for v in override.values()),
            "unbound intervention",
        )
        p.update(override)
    values = {hidden: module.generate(seed, p)}
    values[obs] = module.observe(copy.deepcopy(values[hidden]), p)
    row = {"seed": seed, "inputs": sha(encode(canonical(values[obs]))), "arms": {}}
    for arm in (module.SPEC["baseline"], module.SPEC["proposal"]):
        # Decisions receive only the observation branch, never the world's latent state.
        values[action] = module.decide(copy.deepcopy(values[obs]), p, arm)
        values[outcome] = module.score(copy.deepcopy(values[hidden]), values[action], p)
        result = values[outcome]
        require(
            set(result) == {"score", "recovery"}
            and all(numeric(v) for v in result.values()),
            "invalid endpoint",
        )
        row["arms"][arm] = dict(result, action=sha(encode(canonical(values[action]))))
    return canonical(row)


def summary(rows, s):
    a, b = s["baseline"], s["proposal"]
    x = [r["arms"][b]["score"] - r["arms"][a]["score"] for r in rows]
    sign = 1 if s["direction"] == "max" else -1
    return canonical(
        dict(
            n=len(x),
            delta=statistics.mean(x),
            se=statistics.stdev(x) / math.sqrt(len(x)),
            favorable=sum(v * sign > 0 for v in x),
            adverse=sum(v * sign < 0 for v in x),
            ties=x.count(0),
            means={
                k: {
                    m: statistics.mean(r["arms"][k][m] for r in rows)
                    for m in ("score", "recovery")
                }
                for k in (a, b)
            },
        )
    )


def execute(plan, module, previous=None):
    phases = {}
    for phase in PHASES:
        seeds = list(allocation(phase))
        if previous is None:
            rows = [world(plan, module, phase, i) for i in seeds]
        else:
            rows = previous["phases"][phase]["rows"]
            require([r["seed"] for r in rows] == seeds, "wrong roster")
            for i in [0, -1]:
                require(
                    rows[i] == world(plan, module, phase, seeds[i]),
                    "sample replay drift",
                )
        phases[phase] = dict(
            rows=rows, summary=summary(rows, module.SPEC), sha256=sha(encode(rows))
        )
    return dict(
        schema="gnn-study-result/v1",
        plan_sha256=sha(encode(plan)),
        study=plan["binding"]["id"],
        phases=phases,
    )


def main(argv):
    p = argparse.ArgumentParser(
        prog="gnn-execute study",
        description="Only use trusted local study applications.",
    )
    p.add_argument("command", choices=["plan", "run", "verify", "quick"])
    p.add_argument("key")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--receipt", type=Path)
    args = p.parse_args(argv)
    try:
        plan, module = admit(args.root.resolve(), args.key)
        if args.command == "plan":
            print(encode(plan).decode().strip())
            return 0
        dest = args.receipt or args.root / "evidence" / (args.key + ".json")
        if args.command == "run":
            from .cli import write_receipt

            write_receipt(dest, encode(execute(plan, module)).decode())
        else:
            data = dest.read_bytes()
            expected = execute(
                plan, module, loads(data) if args.command == "quick" else None
            )
            require(encode(expected) == data, "receipt differs from replay")
        print(plan["binding"]["id"], args.command, digest(dest))
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        IndexError,
    ) as exc:
        print("study refused:", exc, file=sys.stderr)
        return 2
    return 0
