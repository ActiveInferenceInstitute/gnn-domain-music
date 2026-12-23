"""Benchmark native RxInfer recovery against paired, synthetic GNN worlds."""

import argparse
from itertools import batched
import json
import math
import os
import random
from pathlib import Path
from statistics import mean
import subprocess

from joint import compile_pair, marginalize
from run import HERE, PROJECT, load_gnn, posterior_check

SCENARIOS = {
    "nominal": {"missing": 0.0, "burst_fraction": 0.0, "substitution": 0.0},
    "dropout": {"missing": 0.35, "burst_fraction": 0.0, "substitution": 0.0},
    "burst": {"missing": 0.0, "burst_fraction": 0.375, "substitution": 0.0},
    "mixed": {"missing": 0.35, "burst_fraction": 0.0, "substitution": 0.25},
}
SYSTEMS = ("predictive_prior", "cue_lookup", "forward_filter", "rxinfer_smoother")
SUBSETS = ("all", "missing", "observed", "substituted")
METRICS = ("accuracy", "brier", "log_loss")


def sample_chain(parameters, bars, rng):
    prior = parameters["prior"]
    labels = range(1, len(prior) + 1)
    transition_columns = list(zip(*parameters["transition"], strict=True))
    states = [rng.choices(labels, prior)[0]]
    for _ in range(1, bars):
        states.append(rng.choices(labels, transition_columns[states[-1] - 1])[0])
    return states


def sample_cues(parameters, states, rng):
    columns = list(zip(*parameters["emission"], strict=True))
    labels = range(1, len(parameters["emission"]) + 1)
    return [rng.choices(labels, columns[state - 1])[0] for state in states]


def world(parameters, bars, rng):
    """Draw one ground truth path and nominal observations from a GNN HMM."""
    states = sample_chain(parameters, bars, rng)
    return states, sample_cues(parameters, states, rng)


def distort(cues, classes, setting, rng):
    """Reuse random variates across scenarios so their dropout masks nest."""
    length = len(cues)
    burst_location = rng.random()
    burst_size = round(length * setting["burst_fraction"])
    burst_start = int(burst_location * (length - burst_size + 1))
    dropout = [rng.random() for _ in cues]
    substitutions = [rng.random() for _ in cues]
    replacement = [rng.randrange(1, classes) for _ in cues]
    result = []
    changed = []
    for index, cue in enumerate(cues):
        if dropout[index] < setting["missing"] or burst_start <= index < burst_start + burst_size:
            result.append(None)
        elif substitutions[index] < setting["substitution"]:
            choice = replacement[index]
            result.append(choice + int(choice >= cue))
            changed.append(index)
        else:
            result.append(cue)
    return result, changed


def forward(model, cues):
    """Propagate predictive priors or condition on cues through the current bar."""
    prior, transition, emission = (model[key] for key in ("prior", "transition", "emission"))
    path = []
    prediction = prior
    for cue in cues:
        if cue is None:
            belief = prediction
        else:
            weighted = [v * likelihood for v, likelihood in zip(prediction, emission[cue - 1], strict=True)]
            total = sum(weighted)
            belief = [v / total for v in weighted]
        path.append(belief)
        prediction = [sum(v * p for v, p in zip(row, belief, strict=True)) for row in transition]
    return path


def trials(spec, seed, count, name):
    if len(spec["parameters"]["labels"]) < 2:
        raise ValueError("Corruption benchmark requires at least two labels")
    cases = []
    for index in range(count):
        parameters = spec["parameters"]
        states, nominal = world(parameters, spec["bars"], random.Random(f"{seed}:{name}:{index}:world"))
        for scenario, setting in SCENARIOS.items():
            cues, changed = distort(nominal, len(parameters["labels"]), setting,
                                    random.Random(f"{seed}:{name}:{index}:corruption"))
            cases.append({"name": name, "scenario": scenario, "world": index,
                          "truth": states, "substituted": changed,
                          "model": parameters | {"cues": cues}})
    return cases


def verify_distributions(path, classes, bars):
    if len(path) != bars:
        raise ValueError("Wrong probability horizon")
    for distribution in path:
        if (len(distribution) != classes or any(not math.isfinite(p) or not 0 <= p <= 1 for p in distribution)
                or not math.isclose(sum(distribution), 1.0, rel_tol=0.0, abs_tol=1e-10)):
            raise ValueError(f"Invalid probability distribution: {distribution}")


def score(truth, path, indices):
    """Return summed proper scores, retaining denominator for pooled estimates."""
    counts = dict.fromkeys(METRICS, 0)
    for idx in indices:
        state = truth[idx] - 1
        probability = path[idx]
        counts["accuracy"] += state == max(range(len(probability)), key=probability.__getitem__)
        counts["brier"] += sum((p - (i == state)) ** 2 for i, p in enumerate(probability))
        counts["log_loss"] -= math.log(max(probability[state], 1e-300))
    return counts


def assess(case, native):
    model, truth = case["model"], case["truth"]
    cues = model["cues"]
    classes = len(model["labels"])
    smoother = native["posterior"]
    discrepancy = posterior_check(model, smoother)
    prior = forward(model, [None] * len(cues))
    lookup = [
        prior[i] if cue is None else [0.95 if j == cue else 0.05 / (classes - 1)
                                      for j in range(1, classes + 1)]
        for i, cue in enumerate(cues)
    ]
    paths = dict(zip(SYSTEMS, (prior, lookup, forward(model, cues), smoother), strict=True))
    for path in paths.values():
        verify_distributions(path, classes, len(truth))
    subsets = {
        "all": list(range(len(truth))),
        "missing": [i for i, cue in enumerate(cues) if cue is None],
        "observed": [i for i, cue in enumerate(cues) if cue is not None],
        "substituted": case["substituted"],
    }
    return {
        subset: {"bars": len(indices),
                 "scores": {system: score(truth, path, indices) for system, path in paths.items()}}
        for subset, indices in subsets.items()
    }, discrepancy


def bootstrap_delta(rows, rng, treatment, comparator, replicates=1000):
    """Percentile bootstrap over whole paired worlds, retaining within-world bars."""
    eligible = [row for row in rows if row["bars"]]
    if not eligible:
        return None
    diffs = [
        (row["bars"], [row["scores"][treatment][metric] - row["scores"][comparator][metric]
                       for metric in METRICS])
        for row in eligible
    ]
    samples = [[] for _ in METRICS]
    for _ in range(replicates):
        sample = rng.choices(diffs, k=len(diffs))
        total = sum(bars for bars, _ in sample)
        for index in range(len(METRICS)):
            samples[index].append(sum(deltas[index] for _, deltas in sample) / total)
    bars = sum(bars for bars, _ in diffs)
    intervals = {}
    for index, metric in enumerate(METRICS):
        values = sorted(samples[index])
        intervals[metric] = {
            "mean": sum(deltas[index] for _, deltas in diffs) / bars,
            "95_percentile_interval": [values[int(q * (replicates - 1))] for q in (0.025, 0.975)],
        }
    return intervals


def aggregate(rows, rng, systems=SYSTEMS, contrast=("rxinfer_smoother", "forward_filter")):
    bars = sum(row["bars"] for row in rows)
    estimates = {}
    if bars:
        for system in systems:
            estimates[system] = {metric: sum(row["scores"][system][metric] for row in rows) / bars
                                 for metric in METRICS}
    return {
        "bars": bars,
        "worlds_with_bars": sum(row["bars"] > 0 for row in rows),
        "estimates": estimates or None,
        "paired_" + ("smoother_minus_filter" if systems == SYSTEMS else "coupled_minus_independent"):
            bootstrap_delta(rows, rng, *contrast),
    }


def native_batch(models, seed):
    packet = {"seed": seed, "models": models}
    completed = subprocess.run(
        [os.environ.get("JULIA", "julia"), "--startup-file=no", f"--project={PROJECT}",
         str(HERE / "infer.jl")],
        input=json.dumps(packet), text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(completed.stdout)


def evaluate(models, worlds, seed):
    cases = [case for name, spec in models.items() for case in trials(spec, seed, worlds, name)]
    response = native_batch([case["model"] for case in cases], seed)
    groups = {}
    exact_error = dict.fromkeys(models, 0.0)
    for case, native in zip(cases, response["results"], strict=True):
        summary, error = assess(case, native)
        exact_error[case["name"]] = max(exact_error[case["name"]], error)
        groups.setdefault((case["name"], case["scenario"]), []).append(summary)
    return {
        "schema": "gnn-domain-music/synthetic-recovery-v1",
        "runtime": response["runtime"],
        "seed": seed,
        "worlds_per_model": worlds,
        "rxinfer_runs": len(cases),
        "scenarios": SCENARIOS,
        "methods": {
            "predictive_prior": "Propagate the initial state prior without using any cue.",
            "cue_lookup": "Place probability 0.95 on the supplied cue and split 0.05 across alternatives. Use the predictive prior when a cue is absent.",
            "forward_filter": "Condition only on cues at or before the target bar.",
            "rxinfer_smoother": "Condition on all supplied cues in the phrase, including later bars.",
        },
        "score_definitions": {
            "accuracy": "Marginal mode correctness, higher is better. Ties use label order.",
            "brier": "Sum of squared multiclass probability errors, lower is better.",
            "log_loss": "Negative natural log probability of the true class, lower is better.",
            "confidence_intervals": "Percentile bootstrap with 1,000 draws of paired worlds, descriptive within each model and scenario.",
        },
        "scope": "Truth and nominal cues follow each fitted GNN. Extra dropout and substitutions stress those assumptions. This is synthetic recovery, not empirical validation on recordings. The smoother has retrospective access unavailable to the filter.",
        "models": {
            name: {
                "gnn_sha256": spec["sha256"],
                "labels": spec["parameters"]["labels"],
                "bars_per_world": spec["bars"],
                "max_error_vs_forward_backward": exact_error[name],
                "scenarios": {
                    scenario: {
                        subset: aggregate([row[subset] for row in groups[name, scenario]],
                                          random.Random(f"{seed}:{name}:{scenario}:{subset}:bootstrap"))
                        for subset in SUBSETS
                    }
                    for scenario in SCENARIOS
                },
            } for name, spec in models.items()
        },
    }


def sample_pair(joint_model, pairs, parts, bars, rng):
    """Sample a coupled latent path, then draw each channel from its own GNN."""
    states = sample_chain(joint_model, bars, rng)
    true_pairs = [pairs[state - 1] for state in states]
    result = []
    for axis, parameters in enumerate(parts):
        truth = [pair[axis] + 1 for pair in true_pairs]
        cues = sample_cues(parameters, truth, rng)
        result.append((truth, cues))
    return result


def compare_coupling(models, config, digest, worlds, seed):
    names = ("harmony", "melody")
    parts = [models[name]["parameters"] for name in names]
    bars = models["harmony"]["bars"]
    pairs, unobserved = compile_pair(config, *(part | {"cues": [None] * bars} for part in parts))
    scenarios = {name: SCENARIOS[name] for name in ("dropout", "burst", "mixed")}
    generators = ("coupled_truth", "independent_truth")
    cases = []
    for generator in generators:
        for index in range(worlds):
            rng = random.Random(f"{seed}:comparison:{index}:world")
            if generator == "coupled_truth":
                draws = sample_pair(unobserved, pairs, parts, bars, rng)
            else:
                draws = [world(part, bars, rng) for part in parts]
            for scenario, setting in scenarios.items():
                inputs = []
                for axis, ((_, cues), part) in enumerate(zip(draws, parts, strict=True)):
                    corrupted, _ = distort(cues, len(part["labels"]), setting,
                                           random.Random(f"{seed}:comparison:{index}:{axis}:corruption"))
                    inputs.append(part | {"cues": corrupted})
                _, joint = compile_pair(config, *inputs)
                cases.append((generator, scenario, draws, inputs, joint))

    response = native_batch([model for *_, inputs, joint in cases for model in (*inputs, joint)], seed)
    systems = ("independent", "coupled")
    subsets = ("all", "missing", "missing_partner_observed", "both_missing")
    results = {}
    exact_error = 0.0
    native_groups = batched(response["results"], 3, strict=True)
    for (generator, scenario, draws, inputs, joint), native in zip(cases, native_groups, strict=True):
        for model, fit in zip((*inputs, joint), native, strict=True):
            exact_error = max(exact_error, posterior_check(model, fit["posterior"]))
            verify_distributions(fit["posterior"], len(model["prior"]), bars)
        for axis, ((truth, _), part, component, name) in enumerate(zip(draws, inputs, native[:2], names, strict=True)):
            cues, partner = part["cues"], inputs[1 - axis]["cues"]
            independent = component["posterior"]
            coupled = marginalize(pairs, native[-1]["posterior"], axis, len(part["labels"]))
            verify_distributions(coupled, len(part["labels"]), bars)
            missing = [i for i, cue in enumerate(cues) if cue is None]
            axes = {
                "all": range(bars),
                "missing": missing,
                "missing_partner_observed": [i for i in missing if partner[i] is not None],
                "both_missing": [i for i in missing if partner[i] is None],
            }
            row = {
                subset: {"bars": len(indices),
                         "scores": {"independent": score(truth, independent, indices),
                                    "coupled": score(truth, coupled, indices)}}
                for subset, indices in axes.items()
            }
            results.setdefault((generator, scenario, name), []).append(row)

    return {
        "scope": "Models are scored on matched worlds and identical corrupted cues. Compatibility is either a property of synthetic truth (matched specification) or an imposed inference assumption (misspecification control). Each part is scored from its marginal probabilities, not a selected joint pair. Distinct cue streams are masked independently.",
        "coupling_gnn_sha256": digest,
        "worlds_per_generator": worlds,
        "rxinfer_runs": len(response["results"]),
        "max_error_vs_forward_backward": exact_error,
        "generators": {
            generator: {
                scenario: {
                    name: {
                        subset: aggregate(
                            [row[subset] for row in results[generator, scenario, name]],
                            random.Random(f"{seed}:{generator}:{scenario}:{name}:{subset}:bootstrap"),
                            systems, ("coupled", "independent"),
                        )
                        for subset in subsets
                    }
                    for name in names
                } for scenario in scenarios
            } for generator in generators
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path for the JSON benchmark receipt")
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--coupling", action="store_true",
                        help="also compare harmony–melody coupling against independent inference")
    args = parser.parse_args()
    if not 1 <= args.worlds <= 128 or args.seed < 0:
        parser.error("--worlds must be in 1–128 and --seed must be nonnegative")
    names = ["harmony", "groove"]
    if (args.models / "melody.gnn.md").is_file():
        names.append("melody")
    models = {name: load_gnn(args.models / f"{name}.gnn.md") for name in names}
    data = evaluate(models, args.worlds, args.seed)
    if args.coupling:
        from run import load_coupling

        if "melody" not in models or models["melody"]["bars"] != models["harmony"]["bars"]:
            parser.error("coupling recovery requires matching melody and harmony horizons")
        config, digest = load_coupling(args.models / "coupling.gnn.md", models["harmony"]["bars"])
        data["coupling_comparison"] = compare_coupling(models, config, digest, args.worlds, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    runs = data["rxinfer_runs"] + data.get("coupling_comparison", {}).get("rxinfer_runs", 0)
    print(f"Wrote {runs} native recovery cases to {args.output}")


if __name__ == "__main__":
    main()
