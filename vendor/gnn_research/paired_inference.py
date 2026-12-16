"""Two-stage outcome models and shared-seed shifts. No optional runtime required."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

from .evidence import encode, fingerprint, stable

PHASES = ("development", "mechanism", "stress")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def predictive(wins, losses, ties, prior=0.5):
    """Independent symmetric beta priors for a decision and a conditional win."""
    require(all(type(x) is int and x >= 0 for x in (wins, losses, ties)), "bad counts")
    require(type(prior) in (int, float) and math.isfinite(prior) and prior > 0, "bad prior")
    decisive = [wins + losses + prior, ties + prior]
    conditional = [wins + prior, losses + prior]

    def first(pair):
        a, b = pair
        scale = max(pair)
        return (a / scale) / ((a / scale) + (b / scale))

    d, q = first(decisive), first(conditional)
    return dict(
        decisive=decisive,
        conditional=conditional,
        predictive=[d * q, 1 - d, d * (1 - q)],
        conditional_identified=wins + losses > 0,
    )


def paired_moments(values):
    """Exact moments of a Dirichlet(1,...,1) weighted mean of vector observations."""
    n = len(values)
    require(n >= 2 and len(values[0]) > 0, "need at least two complete vectors")
    require(
        all(
            len(r) == len(values[0])
            and all(type(v) in (float, int) and math.isfinite(v) for v in r)
            for r in values
        ),
        "invalid values",
    )
    columns = list(zip(*values, strict=True))
    mean = [fmean(c) for c in columns]
    centered = [[x - m for x in c] for c, m in zip(columns, mean, strict=True)]
    cov = [
        [math.fsum(x * y for x, y in zip(a, b, strict=True)) / (n * (n + 1)) for b in centered]
        for a in centered
    ]
    return dict(n=n, mean=mean, covariance=cov, sd=[math.sqrt(v[i]) for i, v in enumerate(cov)])


def extract(receipt, design):
    a, b = design["baseline"], design["proposal"]
    require(a != b and design["direction"] in ("min", "max"), "arm definition")
    orientation = 1 if design["direction"] == "max" else -1
    require(
        receipt["schema"] == "gnn-study-result/v1" and set(receipt["phases"]) == set(PHASES),
        "unexpected study format",
    )
    vectors = {}
    for k in PHASES:
        packet = receipt["phases"][k]
        rows = packet["rows"]
        require(sha256(encode(rows)).hexdigest() == packet["sha256"], "row digest drift")
        seeds = range(10000, 10064) if k == "development" else range(60000, 60128)
        require(
            [row["seed"] for row in rows] == list(seeds)
            and all(type(row["seed"]) is int for row in rows),
            "seed mismatch",
        )
        values = []
        for row in rows:
            arms = row["arms"]
            require(
                set(arms) == {a, b}
                and all(
                    type(arms[arm][m]) in (float, int) and math.isfinite(arms[arm][m])
                    for arm in (a, b)
                    for m in ("score", "recovery")
                ),
                "invalid endpoints",
            )
            values.append(
                [
                    orientation * (arms[b]["score"] - arms[a]["score"]),
                    arms[b]["recovery"] - arms[a]["recovery"],
                ]
            )
        vectors[k] = values
    return vectors


def analyze(vectors, prior=0.5):
    phases = {}
    for name in PHASES:
        rows = vectors[name]
        moments = paired_moments(rows)
        w = sum(v[0] > 0 for v in rows)
        l = sum(v[0] < 0 for v in rows)
        t = len(rows) - w - l
        phases[name] = dict(wins=w, losses=l, ties=t, moments=moments, **predictive(w, l, t, prior))
    changes = [
        [v - u for u, v in zip(m, s, strict=True)]
        for m, s in zip(vectors["mechanism"], vectors["stress"], strict=True)
    ]
    return dict(phases=phases, shift=paired_moments(changes))


def load(root, key):
    require(key in ("primary", "second"), "unknown study")
    folder = root / "studies" / key
    design = json.loads((folder / "design.json").read_bytes())
    path = root / "evidence" / (key + ".json")
    receipt = json.loads(path.read_bytes())
    binding = json.loads((folder / "binding.json").read_bytes())
    require(
        binding["id"] == receipt["study"]
        and binding["key"] == key
        and binding["files"]["operator"] == fingerprint(folder / "operators.py"),
        "binding drift",
    )
    require(
        receipt["study"] == json.loads((root / "domain.json").read_bytes())["id"] + "." + key,
        "wrong assignment",
    )
    files = dict(
        operator=folder / "operators.py",
        model=folder / "model.gnn.md",
        record=folder / "model.record.json",
        settings=root / "settings" / (key + ".json"),
    )
    require(binding["files"] == {k: fingerprint(v) for k, v in files.items()}, "GNN input drift")
    nodes = [design[k] for k in ("latent", "observation", "action")] + ["outcome"]
    plan = dict(
        binding=binding,
        nodes=nodes,
        parameters=design["parameters"],
        settings=design["settings"],
        engine=fingerprint(root / "vendor/gnn_execute/study.py"),
    )
    require(receipt["plan_sha256"] == sha256(encode(plan)).hexdigest(), "plan drift")
    # Verify the specification against the bound operator without importing it.
    import ast

    tree = ast.parse((folder / "operators.py").read_text())
    spec = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SPEC" for t in n.targets)
    )
    for field in ("baseline", "proposal", "direction", "unit"):
        require(
            design[field]
            == ast.literal_eval(next(k.value for k in spec.keywords if k.arg == field)),
            "design drift",
        )
    return receipt["study"], fingerprint(path), extract(receipt, design)


def check_fit(ref, value, path="fit"):
    """Require the same labelled structure, exact counts and close real outputs."""
    if isinstance(ref, dict):
        require(isinstance(value, dict) and ref.keys() == value.keys(), path)
        for k, v in ref.items():
            check_fit(v, value[k], path + "/" + k)
    elif isinstance(ref, list):
        require(isinstance(value, list) and len(ref) == len(value), path)
        for i, (v, w) in enumerate(zip(ref, value, strict=True)):
            check_fit(v, w, path + "/" + str(i))
    elif type(ref) is float:
        require(
            type(value) in (float, int)
            and math.isfinite(value)
            and math.isclose(ref, value, abs_tol=1e-10, rel_tol=1e-10),
            path,
        )
    else:
        require(type(ref) is type(value) and ref == value, path)


def study(root, key, prior=0.5, backend="reference"):
    require(backend in ("reference", "jax"), "unsupported backend")
    ident, digest, vectors = load(root, key)
    selected = analyze(vectors, prior)
    if backend == "jax":
        from .jax_paired import fit

        (actual,) = fit([vectors], prior)
        check_fit(selected, actual)
        selected = actual
    return stable(
        dict(
            schema="gnn-paired-inference/v1",
            study=ident,
            receipt_sha256=digest,
            prior=prior,
            **selected,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("primary", "second"))
    parser.add_argument("--prior", type=float, default=0.5)
    parser.add_argument("--backend", choices=("reference", "jax"), default="reference")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = study(root, args.key, args.prior, args.backend)
    if args.check:
        saved = json.loads((root / "evidence/inference.json").read_bytes())
        reference = study(root, args.key, args.prior)
        require(reference == saved[args.key], "inference reference changed")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
