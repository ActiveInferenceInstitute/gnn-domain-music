"""Source-bound numerical controls for one synthetic model, Python 3.12+."""
from hashlib import sha256
import json
import math
from pathlib import Path
from sys import argv

ROOT = Path(__file__).resolve().parent
PROJECT = "gnn-ensemble-music"


def require(ok, message="Reference identity failed"):
    if not ok:
        raise ValueError(message)


def read_model(root=ROOT):
    data = json.loads((root / "models/record.json").read_text())
    original = (root / "models/reference.gnn.md").read_bytes()
    require(data["sha256"] == sha256(original).hexdigest(), "Stale source receipt")
    require(data["repository"] == PROJECT, "Wrong project")
    require(all(type(v) in (float, int) and math.isfinite(v)
                for v in data["parameters"].values()), "Non-finite input")
    return data


def compute(p):
    """Observe channel 0, predict through B, then observe channel 1."""
    require(all(0 <= v <= 1 for v in p.values()))
    a, b = p["emission_yes"], p["emission_no"]
    d, h, l = p["prior_yes"], p["stay_yes"], p["enter_yes"]
    evidence = d * a + (1 - d) * b
    require(evidence > 0, "Impossible initial observation")
    first = d * a / evidence
    predicted = h * first + l * (1 - first)
    z = predicted * (1 - a) + (1 - predicted) * (1 - b)
    require(z > 0, "Impossible second observation")
    last = predicted * (1 - a) / z
    # Independently enumerate the four hidden-state paths.
    paths = [(prior * obs * trans * out, j)
             for prior, obs, t in [(d, a, h), (1-d, b, l)]
             for j, trans, out in [(0, t, 1-a), (1, 1-t, 1-b)]]
    total = sum(x for x, _ in paths)
    require(abs(total - evidence * z) < 1e-12)
    require(abs(sum(x for x, j in paths if j == 0) / total - last) < 1e-12)
    return {"first_posterior": first, "prediction": predicted,
            "last_posterior": last, "sequence_probability": total}


def run():
    data = read_model()
    values = compute(data["parameters"])
    return {"schema": "gnn-research/reference-v1", "repository": PROJECT,
            "case": data["case"], "stage": "synthetic", "source_sha256": data["sha256"],
            "metrics": {k: round(v, 12) for k, v in values.items()}}


if __name__ == "__main__":
    if argv[1:] == ["--check"]:
        expected = json.loads((ROOT / "tests/expected.json").read_text())
        require(run() == expected, "Expected values or input identity changed")
        print(PROJECT, "synthetic reference passed")
    elif not argv[1:]:
        print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
    else:
        raise SystemExit("Run python reference.py [--check]")
