"""Execute the music GNNs through RxInfer and render their state paths."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from render import arrange, write_midi, write_wav
import joint

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "rx"
if not PROJECT.is_dir():
    PROJECT = HERE.parent / "vendor" / "gnn_research" / "rx"

EQUATIONS = [
    "x[1] ~ Categorical(prior)",
    "x[t] ~ DiscreteTransition(x[t-1], transition)",
    "y[t] ~ DiscreteTransition(x[t], emission)",
]


def assignments(lines):
    values = {}
    for line in lines:
        name, value = line.split("=", 1)
        if name in values:
            raise ValueError(f"Duplicate GNN binding: {name}")
        values[name] = json.loads(value)
    return values


def read_sections(path):
    source = path.read_bytes()
    sections = {}
    for title, body in re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)",
                                  source.decode(), re.M | re.S):
        if title in sections:
            raise ValueError(f"Duplicate GNN section: {title}")
        sections[title] = [line.strip() for line in body.splitlines() if line.strip()]
    return sections, hashlib.sha256(source).hexdigest()


def graph_horizon(sections, variables):
    time = sections["Time"]
    bars = int(time[-1].removeprefix("ModelTimeHorizon="))
    if (time[:3] != ["Dynamic", "DiscreteTime", "TimeUnit=bar"] or len(time) != 4
            or bars < 1 or sections["StateSpaceBlock"] !=
            [f"{variable}[{bars},type=int]" for variable in variables]):
        raise ValueError("Unsupported bar axis")
    return bars


def load_gnn(path):
    sections, digest = read_sections(path)
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["HiddenMarkovModel"]
            or sections["Equations"] != EQUATIONS
            or sections["Connections"] != ["x>x", "x>y"]):
        raise ValueError(f"Unsupported graph in {path.name}")
    bars = graph_horizon(sections, ("x", "y"))
    parameters = assignments(sections["InitialParameterization"])
    if set(parameters) != {"labels", "prior", "transition", "emission"}:
        raise ValueError(f"Unexpected probability bindings in {path.name}")
    labels = parameters["labels"]
    n = len(labels)
    if not labels or any(not isinstance(label, str) or not label for label in labels) or len(set(labels)) != n:
        raise ValueError(f"Invalid labels in {path.name}")
    if len(parameters["prior"]) != n:
        raise ValueError(f"Invalid prior axis in {path.name}")
    distributions = [parameters["prior"]]
    for key in ("transition", "emission"):
        matrix = parameters[key]
        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError(f"Invalid {key} axes in {path.name}")
        distributions.extend(zip(*matrix, strict=True))
    for distribution in distributions:
        if (any(type(p) not in (int, float) or not math.isfinite(p) or p <= 0
                for p in distribution) or not math.isclose(sum(distribution), 1, abs_tol=1e-12, rel_tol=0)):
            raise ValueError(f"Expected strictly positive normalized probability columns in {path.name}")
    limit = execution_bound(sections, bars)
    return {
        "bars": bars,
        "limit": limit,
        "sha256": digest,
        "parameters": parameters,
        "playback": assignments(sections["MIDIPlayback"]),
    }


def execution_bound(sections, bars):
    bounds = assignments(sections.get("ExecutionBounds", []))
    if not bounds:
        return bars
    limit = bounds.get("max_bars")
    if set(bounds) != {"max_bars"} or type(limit) is not int or not bars <= limit <= 256:
        raise ValueError("Invalid execution bar limit")
    return limit


def load_coupling(path, bars):
    sections, digest = read_sections(path)
    if (sections["GNNVersionAndFlags"] != ["GNN v1"]
            or sections["GNNSection"] != ["CoupledHiddenMarkovModel"]
            or sections["Equations"] != joint.EQUATIONS
            or sections["Connections"] != joint.CONNECTIONS):
        raise ValueError(f"Unsupported coupling graph in {path.name}")
    default = graph_horizon(sections, ("x", "y_harmony", "y_melody"))
    if not 1 <= bars <= execution_bound(sections, default):
        raise ValueError(f"Unsupported number of bars for {path.name}")
    return assignments(sections["InitialParameterization"]), digest


def posterior_check(model, posterior, filtered=None, *, tolerance=1e-10):
    """Independent normalized forward/backward recursion on the same finite HMM."""
    p, t, e, cues = (model[key] for key in ("prior", "transition", "emission", "cues"))
    n = len(p)
    if len(posterior) != len(cues) or any(len(row) != n for row in posterior):
        raise ValueError("Wrong RxInfer posterior shape")

    def normalize(row):
        return [v / sum(row) for v in row]

    likelihoods = model.get("likelihoods")
    if likelihoods is None:
        likelihoods = [e[cue - 1] if cue is not None else [1] * n for cue in cues]
    forward = [normalize([a * b for a, b in zip(p, likelihoods[0], strict=True)])]
    for likelihood in likelihoods[1:]:
        forward.append(normalize([
            likelihood[i] * sum(t[i][j] * forward[-1][j] for j in range(n))
            for i in range(n)
        ]))
    errors = []
    if filtered is not None:
        errors.extend(abs(actual - expected)
                      for a, b in zip(filtered, forward, strict=True)
                      for actual, expected in zip(a, b, strict=True))
    backwards = [1] * n
    for i in reversed(range(len(cues))):
        reference = normalize([a * b for a, b in zip(forward[i], backwards, strict=True)])
        errors.extend(abs(a - b) for a, b in zip(reference, posterior[i], strict=True))
        backwards = normalize([
            sum(t[j][k] * likelihoods[i][j] * backwards[j] for j in range(n))
            for k in range(n)
        ])
    if any(not math.isfinite(error) or error > tolerance for error in errors):
        raise ValueError(f"RxInfer and forward/backward recursion disagree (max error {max(errors):.3g})")
    return max(errors)


def native_execute(packet):
    completed = subprocess.run(
        [os.environ.get("JULIA", "julia"), "--startup-file=no", f"--project={PROJECT}",
         str(HERE / "infer.jl")],
        input=json.dumps(packet, allow_nan=False), text=True, stdout=subprocess.PIPE, check=True,
    )
    return json.loads(completed.stdout)


def cue_packet(spec, observed, name):
    labels = spec["parameters"]["labels"]
    if not isinstance(observed, list) or not 1 <= len(observed) <= spec["limit"]:
        raise ValueError(f"Expected between 1 and {spec['limit']} {name} cues")
    for cue in observed:
        if cue is not None and cue not in labels:
            raise ValueError(f"Unknown {name} cue {cue!r}; expected one of {labels} or null")
    cues = [None if label is None else labels.index(label) + 1 for label in observed]
    return spec["parameters"] | {"cues": cues}


def modes(distributions):
    return [max(range(len(p)), key=p.__getitem__) for p in distributions]


def component(result, axis, pairs, labels):
    """Project paired decisions and uncertainty onto one musical part."""
    size = len(labels)
    return {
        "posterior": joint.marginalize(pairs, result["posterior"], axis, size),
        "filtered": joint.marginalize(pairs, result["filtered"], axis, size),
        "posterior_played": [pairs[i][axis] for i in modes(result["posterior"])],
        "filtered_played": [pairs[i][axis] for i in modes(result["filtered"])],
        **{key: [pairs[i - 1][axis] + 1 for i in result[key]]
           for key in ("states", "sampled", "samples")},
    }


def run(args):
    specs = {name: load_gnn(args.models / f"{name}.gnn.md") for name in ("harmony", "groove")}
    melody_file = args.models / "melody.gnn.md"
    if melody_file.is_file() and not args.without_melody:
        specs["melody"] = load_gnn(melody_file)
    harmony, groove = (specs[name]["playback"] for name in ("harmony", "groove"))

    if args.midi:
        from midi_input import read_cues

        observations = read_cues(args.midi, specs["harmony"], specs["groove"], specs.get("melody"))
        input_path = args.midi
    else:
        input_path = args.observations or HERE / "observations.json"
        observations = json.loads(input_path.read_bytes())
        if "melody" not in observations:
            specs.pop("melody", None)

    models = {name: cue_packet(spec, observations[name], name) for name, spec in specs.items()}
    bars = len(models["harmony"]["cues"])
    if any(len(model["cues"]) != bars for model in models.values()):
        raise ValueError("All cue streams must cover the same bars")
    coupling_file = args.models / "coupling.gnn.md"
    coupled = "melody" in specs and coupling_file.is_file() and not args.uncoupled
    executed = models.copy()
    if coupled:
        config, coupling_digest = load_coupling(coupling_file, bars)
        pairs, paired_model = joint.compile_pair(config, models["harmony"], models["melody"])
        # Coupled parts are solved once on the Cartesian graph. Groove
        # remains a separate model and joins only at arrangement time.
        executed = {"groove": models["groove"], "joint": paired_model}

    native = native_execute({"seed": args.seed, "models": list(executed.values()), "details": True})
    results = dict(zip(executed, native["results"], strict=True))
    errors = {name: posterior_check(model, results[name]["posterior"], results[name]["filtered"])
              for name, model in executed.items()}

    receipt = {
        "schema": "gnn-domain-music/playable-v2",
        "runtime": native["runtime"], "seed": args.seed,
        "input": {"kind": "midi" if args.midi else "symbolic", "name": input_path.name,
                  "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()},
        "clock": {"bars": bars, **{k: harmony[k] for k in ("ppq", "tempo_us_per_quarter", "beats_per_bar")}},
        "models": {}, "exports": {},
    }
    if coupled:
        augmented = results.pop("joint")
        labels = [models["harmony"]["labels"], models["melody"]["labels"]]
        receipt["joint"] = {
            "gnn_sha256": coupling_digest,
            "labels": [[labels[0][h], labels[1][m]] for h, m in pairs],
            "posterior": augmented["posterior"], "filtered": augmented["filtered"],
            "mode_pairs": modes(augmented["posterior"]),
            "max_error_vs_forward_backward": errors["joint"],
        }
        for axis, name in enumerate(("harmony", "melody")):
            results[name] = component(augmented, axis, pairs, labels[axis])
            errors[name] = errors["joint"]

    paths = {name: {} for name in ("observed", "filtered", "posterior", "posterior_sample", "generated")}
    for name, spec in specs.items():
        model = models[name]
        result = results[name]
        labels = model["labels"]
        posterior_mode = modes(result["posterior"])
        filtered_mode = modes(result["filtered"])
        observed = [None if cue is None else cue - 1 for cue in model["cues"]]
        paths["observed"][name] = observed
        paths["posterior"][name] = result.get("posterior_played", posterior_mode)
        paths["filtered"][name] = result.get("filtered_played", filtered_mode)
        paths["posterior_sample"][name] = [i - 1 for i in result["sampled"]]
        paths["generated"][name] = [i - 1 for i in result["states"]]
        receipt["models"][name] = {
            "gnn_sha256": spec["sha256"], "labels": labels, "observed": observations[name],
            "posterior": result["posterior"], "filtered": result["filtered"],
            "marginal_modes": [labels[i] for i in posterior_mode],
            "filtered_modes": [labels[i] for i in filtered_mode],
            "posterior_played": [labels[i] for i in paths["posterior"][name]],
            "filtered_played": [labels[i] for i in paths["filtered"][name]],
            "max_error_vs_forward_backward": errors[name],
            "sampled_states": [labels[i - 1] for i in result["sampled"]],
            "generated_states": [labels[i - 1] for i in result["states"]],
            "generated_cues": [labels[i - 1] for i in result["samples"]],
        }
    melody = specs["melody"]["playback"] if "melody" in specs else None
    arrangements = {
        name: arrange(harmony, groove, values["harmony"], values["groove"], melody, values.get("melody"))
        for name, values in paths.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    # Finish encoding before replacing any existing take. Publish the
    # receipt last so a listener can check which media belongs to this run.
    with TemporaryDirectory(prefix=".render-", dir=args.output) as temporary:
        stage = Path(temporary)
        for name, score in arrangements.items():
            midi = stage / f"{name}.mid"
            write_midi(midi, score)
            export = {
                "midi_sha256": hashlib.sha256(midi.read_bytes()).hexdigest(),
                "notes_by_part": {part: len(notes) for part, (_, _, notes) in score.tracks.items()},
                "audio_sha256": {},
            }
            if not args.midi_only:
                audio = stage / f"{name}.wav"
                write_wav(audio, score)
                export["audio_sha256"]["wav"] = hashlib.sha256(audio.read_bytes()).hexdigest()
            receipt["exports"][name] = export
        for path in stage.iterdir():
            path.replace(args.output / path.name)
        staged_receipt = stage / "inference.json"
        staged_receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        staged_receipt.replace(args.output / staged_receipt.name)
    for name, data in receipt["models"].items():
        print(f"{name}: {bars} bars, max native probability error {data['max_error_vs_forward_backward']:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--observations", type=Path, help="Label sequences in JSON")
    sources.add_argument("--midi", type=Path, help="Extract cues from an existing Standard MIDI File")
    parser.add_argument("--without-melody", action="store_true")
    parser.add_argument("--uncoupled", action="store_true", help="Solve harmony and melody independently")
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--midi-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed < (1 << 63):
        parser.error("--seed must be a nonnegative signed 64-bit integer")
    try:
        run(args)
    except (KeyError, ValueError) as exc:
        parser.exit(2, f"Invalid music input: {exc}\n")
