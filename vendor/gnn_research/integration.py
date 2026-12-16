"""Offline, independent cross-checks of the publication model and the finite filter."""

from hashlib import sha256
from pathlib import Path
from math import fsum, log, isfinite, isclose
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "integration"
LOCK = json.loads((LIB / "sources.json").read_bytes())


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def authenticate():
    files = {p.relative_to(LIB).as_posix() for p in (LIB / "src").rglob("*.py")}
    require(
        files == {k for k in LOCK["files"] if k.endswith(".py")},
        "Import surface changed",
    )
    for path, expected in LOCK["files"].items():
        source = LIB / path
        require(source.resolve().is_relative_to(LIB) and digest(source) == expected, path)


authenticate()
sys.path.insert(0, str(LIB / "src"))
from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.parsers.markdown_serializer import MarkdownSerializer
from gnn.ontology.bridge import (
    declared_label_index,
    load_ontology_bridge,
    resolve_declared_label,
    verify_ontology_pin,
)
from fep_formal.methods.probes import extended_kl, exponential_tilt

for package in (
    MarkdownGNNParser,
    MarkdownSerializer,
    resolve_declared_label,
    extended_kl,
    exponential_tilt,
):
    require(
        Path(sys.modules[package.__module__].__file__).resolve().is_relative_to(LIB),
        "External dependency shadowed locked source",
    )


def law(xs):
    require(
        xs
        and all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 1 for x in xs)
        and abs(fsum(xs) - 1) < 1e-12,
        "Invalid probability law",
    )
    return xs


def h(xs):
    return -fsum(p * log(p) for p in law(xs) if p)


def channel(prior, rows):
    law(prior)
    require(len(rows) == len(prior) and len(set(map(len, rows))) == 1, "Axis mismatch")
    for row in rows:
        law(row)
    mixture = [
        fsum(w * x for x, w in zip(col, prior, strict=True)) for col in zip(*rows, strict=True)
    ]
    gain = fsum(w * extended_kl(row, mixture) for w, row in zip(prior, rows, strict=True) if w)
    remaining = 0.0
    posteriors = []
    for j, prob in enumerate(mixture):
        if prob == 0:
            posteriors.append(None)
            continue
        post = law([w * row[j] / prob for w, row in zip(prior, rows, strict=True)])
        require(
            all(
                abs(prob * z - w * row[j]) < 1e-12
                for z, w, row in zip(post, prior, rows, strict=True)
            ),
            "Posterior",
        )
        remaining += prob * h(post)
        posteriors.append(post)
    require(abs(h(prior) - remaining - gain) < 1e-12, "Entropy and row KL disagree")
    return {
        "information_nats": round(gain, 13),
        "predictive": mixture,
        "posterior": posteriors,
    }


def action_first(tensor):
    """Convert A[report,state,action] to A[action,report,state] without a flat reshape."""
    require(tensor and all(len(x) == 2 for x in tensor), "Expected two states")
    require(all(len(a) == 3 for row in tensor for a in row), "Expected three actions")
    return [[[row[s][a] for s in range(2)] for row in tensor] for a in range(3)]


def check_sensing(acq):
    first, last = acq["first_channel"], acq["last_channel"]
    t = acq["transition"]
    d = acq["initial_belief"]
    prior = [d, 1 - d]
    early = channel(prior, first)
    for x in t:
        law([x, 1 - x])
    count = 0
    for row in acq["sweep"]:
        plans = row["plans"]
        require(len(plans) == 2 + 2 ** len(first[0]), "Incomplete policy set")
        fixed = [p["risk"] for p in plans if p["fixed"]]
        require(
            len(fixed) == 4 and min(fixed) >= min(p["risk"] for p in plans),
            "Fixed embedding",
        )
        require(abs(min(fixed) - row["fixed_risk"]) < 1e-12, "Fixed value")
        for option in row["options"]:
            law([b["mass"] for b in option["branches"]])
            for b in option["branches"]:
                i = b["index"]
                posterior = prior if i == -1 else early["posterior"][i]
                predicted = fsum(w * x for w, x in zip(posterior, t, strict=True))
                require(abs(predicted - b["predicted"]) < 1e-12, "Transition mismatch")
                gain = channel([predicted, 1 - predicted], last)["information_nats"]
                delta = gain - row["costs"][1]
                require(abs(b["skip"] - b["read"] - delta) < 1e-12, "Fee identity")
                require(
                    b["buy_last"] == (b["read"] < b["skip"] - 1e-14),
                    "Numerical tie rule",
                )
                if abs(delta) > 1e-12:
                    require(b["buy_last"] == (delta > 0), "Read decision")
                count += 1
    info = dict(
        first=early,
        last=channel(prior, last),
        reachable_checks=count,
        scales=len(acq["sweep"]),
        zero_mass_policy="no contribution",
        comparison="strict improvement greater than 1e-14 nats",
    )
    if len(first[0]) == 3:
        import reference

        p = reference.read_model()["parameters"]
        states = [first, last, [[0.0, 0.0, 1.0]] * 2]
        source = [[[a[s][o] for a in states] for s in range(2)] for o in range(3)]
        converted = action_first(source)
        runs = [channel(prior, list(zip(*a, strict=True))) for a in converted]
        reference_values = reference.evaluate(p, p["copy_probability"])["actions"]
        net = []
        for name, result in zip(reference.ACTIONS, runs, strict=True):
            r = reference_values[name]
            require(
                abs(result["information_nats"] - r["gain"]) < 1e-12,
                "Action information mismatch",
            )
            net.append(p["precision"] * (r["gain"] - r["cost"]))
        weights = exponential_tilt([1 / 3] * 3, net)
        require(
            all(
                abs(w - reference_values[a]["probability"]) < 1e-12
                for a, w in zip(reference.ACTIONS, weights, strict=True)
            ),
            "Tilt mismatch",
        )
        info.update(action_report_state=converted, report_state_action=source, policy=weights)
    else:
        import reference

        metrics = reference.compute(reference.read_model()["parameters"])
        pred = fsum(x * y for x, y in zip(early["posterior"][0], t, strict=True))
        final = channel([pred, 1 - pred], last)["posterior"][1][0]
        require(abs(final - metrics["last_posterior"]) < 1e-12, "Filter mismatch")
        info.update(
            last_posterior=final,
            transition_next_previous_action=[[[x] for x in t], [[1 - x] for x in t]],
        )
    return info


def graph(model):
    return dict(
        name=model.model_name,
        axes={x.name: x.dimensions for x in model.variables},
        parameters={x.name: x.value for x in model.parameters},
        edges=[
            [x.source_variables, x.connection_type.name, x.target_variables]
            for x in model.connections
        ],
        annotations={m.variable_name: m.ontology_term for m in model.ontology_mappings},
        horizon=model.time_specification.horizon,
    )


def parse(text):
    parsed = MarkdownGNNParser().parse_string(text)
    require(
        parsed.success and not parsed.errors and not parsed.warnings,
        (parsed.errors, parsed.warnings),
    )
    return parsed.model


def analyze():
    pin = verify_ontology_pin()
    require(
        pin["verified"] and digest(LIB / "ontology.json") == pin["pin"]["exportSha256"],
        "Ontology lock",
    )
    terms = {t["id"]: t for t in json.loads((LIB / "ontology.json").read_bytes())["terms"]}
    index = declared_label_index(load_ontology_bridge())
    mapping = json.loads((LIB / "annotations.json").read_text())
    output = {"upstream": LOCK["revisions"], "files": {}, "bridge": pin["sha256"]}
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "models").glob("**/*.gnn.md")}
    require(set(mapping) == actual, "Model roster mismatch")
    for path, roles in mapping.items():
        source = ROOT / path
        raw = source.read_text()
        original = graph(parse(raw))
        require(set(roles) <= set(original["axes"]), "Unknown variable")
        core = re.sub(r"## ActInfOntologyAnnotation\n.*?(?=## Footer)", "", raw, flags=re.S)
        block = (
            "## ActInfOntologyAnnotation\n"
            + "\n".join(k + "=" + v for k, v in roles.items())
            + "\n\n"
        )
        model = parse(core.replace("## Footer", block + "## Footer"))
        compiled = graph(model)
        require(compiled["annotations"] == roles, "Ignored ontology mapping")
        require(
            graph(parse(MarkdownSerializer().serialize(model))) == compiled,
            "Round-trip mismatch",
        )
        for k in ("edges", "axes", "parameters", "horizon", "name"):
            require(original[k] == compiled[k], "Overlay modified " + k)
        resolutions = {}
        for role, label in roles.items():
            result = resolve_declared_label(label, index)
            require(
                result.status == "resolved" and result.identifier in terms,
                "Unknown role " + label,
            )
            resolutions[role] = result.identifier
        output["files"][path] = dict(
            sha256=digest(source),
            graph=compiled,
            identifiers=resolutions,
            original_labels=original["annotations"],
            local_roles=sorted(set(compiled["axes"]) - set(roles)),
        )
    if actual:
        import reference

        require(
            output["files"]["models/reference.gnn.md"]["graph"]["parameters"]
            == reference.read_model()["parameters"],
            "Parameters changed",
        )
        output["finite_law"] = check_sensing(
            json.loads((ROOT / "evidence/acquisition.json").read_bytes())
        )
    elif (ROOT / "cases.json").exists():
        controls = json.loads((ROOT / "cases.json").read_text())
        output["passive_channels"] = {}
        for name, case in controls.items():
            p = case["parameters"]
            if "emission_yes" in p:
                d = p["prior_yes"]
                output["passive_channels"][name] = channel(
                    [d, 1 - d],
                    [[x, 1 - x] for x in (p["emission_yes"], p["emission_no"])],
                )
        require(len(output["passive_channels"]) == 7, "Control count changed")
    else:
        registry = json.loads((ROOT / "registry.json").read_text())
        output["role"] = "Provenance audit only. No physical observation model."
        output["domain_roster"] = [x["repo"] for x in registry if x["id"].isdigit()]
        require(len(set(output["domain_roster"])) == 10, "Incomplete registry")
    return output


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    data = json.dumps(analyze(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    target = ROOT / "evidence/integration.json"
    if sys.argv[1:] == ["--record"]:
        target.write_text(data)
    else:
        require(
            sys.argv[1:] == [] and json.loads(target.read_bytes()) == json.loads(data),
            "Review the integration receipt",
        )
    print("Verified semantic and numerical controls")
