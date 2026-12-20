"""Export the native capped tempo matrices for a benchmark's audible takes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from coupled_midi.benchmark import mask_centers, verify_mask
from coupled_midi.model import load_coupled_models, prepare_pair
from coupled_midi.refined_tempo import load_tempo_spec, prepare_tempo
from coupled_midi.tempo_gate import matrix_trace
from real_midi.engine import AUDIT_TOLERANCE, infer_batch, load_models, prepare
from real_midi.study import load_work, save_json, sha
from run import posterior_check

HERE = Path(__file__).resolve().parent


def export(directory, corpus, models):
    report_path = directory / "benchmark.json"
    report = json.loads(report_path.read_bytes())
    for method, model_names in report["model_sha256"].items():
        folder = HERE.parent / "real_midi" / "models" if method == "baseline" else models
        for filename, digest in model_names.items():
            if sha(folder / filename) != digest:
                raise ValueError(f"Model digest changed for {filename}")

    baseline = load_models(HERE.parent / "real_midi" / "models")
    coupled = load_coupled_models(models)
    tempo_spec = load_tempo_spec(models / "refined_tempo.gnn.md")
    entries = []
    for work in report["provenance"]["works"]:
        name = work["id"]
        if name not in report["demos"]:
            continue
        seed = report["demo_seed"]
        trial = next(item for item in report["trials"] if item["work"] == name and item["seed"] == seed)
        score, targets = load_work(corpus, work)
        plan = mask_centers(score, targets, seed)
        if plan != trial["mask_centers"]:
            raise ValueError("Capped matrix export changed the benchmark cue mask")
        case = prepare(score, baseline, plan, "change_gap", seed)
        verify_mask(case, targets)
        entries.append((name, case))
    first = infer_batch([case.models[-1] for _, case in entries])
    packets, descriptors = [], []
    for (name, case), native in zip(entries, first["results"], strict=True):
        # Only the already-defined meter posterior informs this tempo graph.
        # No note posterior is required to reconstruct the capped tempo packet.
        published = prepare_pair(case, [None] * (len(case.models) - 1) + [native], coupled)
        packet, aux = prepare_tempo(case, published, tempo_spec)
        packets.append(packet)
        descriptors.append((name, SimpleNamespace(
            case=case, published=published, tempo=packet,
            status=["meter gate disabled"] * case.pulse.size,
            witnessed=set(aux.reentries), applied=set(aux.reentries),
        )))
    fitted = infer_batch(packets)
    if first["runtime"] != report["runtime"] or fitted["runtime"] != report["runtime"]:
        raise ValueError("Capped matrix export must use the benchmark native runtime")
    result = {}
    for (name, descriptor), packet, result_native in zip(descriptors, packets, fitted["results"], strict=True):
        posterior = result_native["posterior"]
        error = posterior_check(packet, posterior, tolerance=AUDIT_TOLERANCE)
        trace = matrix_trace(descriptor, posterior, [sum(row[1::2]) for row in posterior])
        trace["summary"] = "Native capped tempo graph before the meter gate is applied."
        destination = directory / name / "matrix_capped.json"
        save_json(destination, trace)
        result[name] = {"path": destination.relative_to(directory).as_posix(), "sha256": sha(destination),
                        "native_max_error": error}
    save_json(directory / "capped-matrices.json", {
        "benchmark_sha256": sha(report_path), "runtime": fitted["runtime"], "works": result,
    })
    print(f"Exported {len(result)} capped tempo matrices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_directory", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=HERE / "models")
    args = parser.parse_args()
    export(args.benchmark_directory, args.corpus, args.models)
