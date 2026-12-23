"""Long-dwell compressed semi-Markov benchmark on verified Mutopia excerpts."""

import argparse
from dataclasses import replace
from html import escape
import json
from pathlib import Path
from statistics import mean

from coupled_midi.benchmark import BASELINE, verify_mask
from coupled_midi.flat_prior_benchmark import (
    _apply_cuts_to_score, _export_media, infer_semi_markov_batch,
)
from coupled_midi.long_dwell import (
    load_long_dwell_model, prepare_long_dwell_stage, summarize_long_dwell,
)
from coupled_midi.long_dwell_source import read_long_dwell_cue
from coupled_midi.tempo_gate import HERE
from coupled_midi.tempo_plateau_benchmark import mask_plan, registered_case
from real_midi.engine import load_models
from real_midi.study import load_work, parse_seeds, save_json, sha

ROOT = HERE.parent
CORPUS = ROOT / "real_midi/long_dwell_challenge"
DEFAULT_FREEZE = HERE / "long-dwell-protocol.json"
ARMS = ("flat_compressed", "geom_compressed")


def _freeze_paths():
    return [
        HERE / "flat-prior-protocol.json",
        HERE / "learned-weights-protocol.json",
        HERE / "multi-cut-protocol.json",
        ROOT / "real_midi/meter_change_proofs/registry.json",
        HERE / "meter_change_proofs.py",
        HERE / "meter_change_source.py",
        Path(__file__).resolve(),
        HERE / "long_dwell.py",
        HERE / "long_dwell_source.py",
        HERE / "models/long_dwell_compressed.gnn.md",
        CORPUS / "provenance.json",
        CORPUS / "README.md",
        CORPUS / "grieg-op65-6.ly",
        CORPUS / "grieg-op65-6.mid",
        CORPUS / "naujalis-op7-popule.ly",
        CORPUS / "naujalis-op7-popule.mid",
    ]


def write_freeze(path, seeds):
    payload = {
        "schema": "gnn-domain-music/long-dwell-protocol-v1",
        "parent_protocol": {
            "path": "coupled_midi/flat-prior-protocol.json",
            "sha256": sha(HERE / "flat-prior-protocol.json"),
        },
        "seeds": list(seeds),
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in _freeze_paths()},
    }
    save_json(path, payload)
    return payload


def check_freeze(path, seeds):
    data = json.loads(Path(path).read_bytes())
    if list(data["seeds"]) != list(seeds):
        raise ValueError("Frozen seeds changed")
    if sha(HERE / "flat-prior-protocol.json") != data["parent_protocol"]["sha256"]:
        raise ValueError("Parent flat-prior protocol changed")
    for rel, expected in data["sha256"].items():
        actual = sha(ROOT / rel)
        if actual != expected:
            raise ValueError(f"Frozen input changed: {rel} ({actual} != {expected})")
    return {"path": Path(path).name, "sha256": sha(Path(path)), "inputs": data["sha256"]}


def _load_items(seeds):
    provenance = json.loads((CORPUS / "provenance.json").read_bytes())
    base_specs = load_models(BASELINE / "models")
    items = []
    for work in provenance["works"]:
        score, targets = load_work(CORPUS, work)
        cue = read_long_dwell_cue(
            CORPUS / work["score_source_file"], work["score_source_sha256"], work["sequence_cue"]
        )
        cases = []
        for seed in seeds:
            plan = mask_plan(work, score, targets, seed)
            case, _ = registered_case(work, score, base_specs, plan, seed)
            verify_mask(case, targets)
            cases.append((seed, case, plan))
        items.append((work, score, targets, cue, cases))
    return provenance, items


def run(output, seeds, freeze_path, development, preflight, write_freeze_flag, midi_only):
    if write_freeze_flag:
        payload = write_freeze(freeze_path, seeds)
        print(f"Wrote freeze {freeze_path} ({len(payload['sha256'])} inputs, sha256={sha(freeze_path)})")
        return
    freeze = None if development else check_freeze(freeze_path, seeds)
    spec = load_long_dwell_model()
    provenance, items = _load_items(seeds)

    if preflight:
        payload = {"freeze": freeze, "works": {}}
        for work, score, targets, cue, cases in items:
            rows = []
            for seed, case, plan in cases:
                st = prepare_long_dwell_stage(case, cue, spec, excerpt_start_tick=work["excerpt"][0], onset_prior_mode="flat")
                rows.append({
                    "seed": seed,
                    "gap_ticks": [case.pulse.tick(st.gap[0]), case.pulse.tick(st.gap[1])],
                    "support_ticks": [case.pulse.tick(t) for t in st.supported_starts],
                    "state_count": st.state_count,
                    "expanded_state_count": st.expanded_state_count,
                    "compression_ratio": st.expanded_state_count / st.state_count,
                    "n_pulses": case.pulse.size,
                    "dwell_pulses": list(st.dwell_pulses),
                    "reference_cuts": list(targets["tempo"]),
                })
            payload["works"][work["id"]] = rows
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "preflight.json", payload)
        print(json.dumps(payload, indent=2))
        return

    jobs, job_meta = [], []
    for work, score, targets, cue, cases in items:
        wid = work["id"]
        ex0 = work["excerpt"][0]
        for seed, case, plan in cases:
            for arm in ARMS:
                mode = "flat" if arm == "flat_compressed" else "geometric"
                stage = prepare_long_dwell_stage(
                    case, cue, spec, excerpt_start_tick=ex0, onset_prior_mode=mode,
                )
                job_meta.append((len(jobs), arm, wid, seed, stage, list(targets["tempo"]), case, score))
                jobs.append(stage.packet)
    print(f"Dispatching {len(jobs)} native RxInfer long-dwell compressed chains...", flush=True)
    raw = infer_semi_markov_batch(jobs)
    posteriors = [item["posterior"] for item in raw["results"]]
    rows = []
    max_err = 0.0
    for idx, arm, wid, seed, stage, ref_cuts, case, score in job_meta:
        summary = summarize_long_dwell(stage, posteriors[idx], ref_cuts)
        max_err = max(max_err, summary["native_max_error"])
        rows.append({"work": wid, "seed": seed, "arm": arm, **summary})

    summary = {}
    for arm in ARMS:
        by_work = {}
        for work, *_ in items:
            wid = work["id"]
            wr = [r for r in rows if r["arm"] == arm and r["work"] == wid]
            by_work[wid] = {
                "masks": len(wr),
                "exact": sum(bool(r["exact"]) for r in wr),
                "mean_prob_true_onset": mean(r["prob_true_onset"] for r in wr),
                "mean_abs_cut_error_quarters": mean(abs(e) for r in wr for e in r["cut_errors_quarters"]),
                "mean_entropy_bits": mean(r["entropy_bits"] for r in wr),
                "state_count": wr[0]["state_count"],
                "expanded_state_count": wr[0]["expanded_state_count"],
                "compression_ratio": wr[0]["compression_ratio"],
                "n_pulses": wr[0]["n_pulses"],
                "support_ticks": wr[0]["support_ticks"],
            }
        summary[arm] = by_work

    report = {
        "schema": "gnn-domain-music/long-dwell-benchmark-v1",
        "native_runtime": raw["runtime"],
        "holdout": not development,
        "freeze": freeze,
        "seeds": list(seeds),
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_err,
        "model": {k: v for k, v in spec.items() if k != "sha256"} | {"sha256": spec["sha256"]},
        "corpus": provenance,
        "summary": summary,
        "rows": rows,
        "protocol": {
            "primary": "flat telescoping onset hazard with duration-run-length sparse hazard compression on verified fixed published dwells",
            "baseline": "geometric onset hazard over the same compressed states (survival-bias negative control)",
            "states": "1 + |S| * (len(rates)-1) run-length segment states; independent of dwell pulse count",
            "dwell_threshold": "enrolled works have 164q (328 pulses at steps=2) and 140q (280 pulses) middle dwells, both >32 pulses",
            "proof_binding": "every cue must pass its meter-change-aware LilyPond proof and source SHA-256 comparison before inference",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "benchmark.json", report)
    save_json(output / "statistics.json", {
        "total_native_chains": len(jobs),
        "max_inhomogeneous_fb_error": max_err,
        "summary": summary,
    })
    for row in rows:
        if row["seed"] == seeds[0]:
            folder = output / row["work"]
            folder.mkdir(parents=True, exist_ok=True)
            save_json(folder / f"{row['arm']}_trace.json", row)

    if not midi_only:
        demos = {}
        for work, score, targets, cue, cases in items:
            wid = work["id"]
            seed, case, plan = cases[0]
            row = next(r for r in rows if r["work"] == wid and r["seed"] == seed and r["arm"] == "flat_compressed")
            stage = next(stage for idx, arm, wid2, seed2, stage, *_ in job_meta
                         if wid2 == wid and seed2 == seed and arm == "flat_compressed")
            pulse_ticks = [case.pulse.tick(i) for i in range(case.pulse.size)]
            lo, hi = case.pulse.tick(stage.gap[0]), case.pulse.tick(stage.gap[1])
            observed_score = replace(
                score, tempos=tuple(e for e in score.tempos if not lo <= e.tick < hi)
            )
            recovered_score = _apply_cuts_to_score(score, case, stage.gap, stage.rates, row["cut_ticks"])
            folder = output / wid
            folder.mkdir(parents=True, exist_ok=True)
            variants, assets = {}, {}
            for name, take in (("original", score), ("observed", observed_score), ("recovered", recovered_score)):
                variant, asset = _export_media(folder, output, name, take, pulse_ticks, True)
                variants[name] = variant
                assets[name] = asset
            demos[wid] = {
                "title": work["title"],
                "attribution": f"{work['composer']} · {work['license']} · Mutopia {work['mutopia_id']}",
                "source_url": work["source_page"],
                "summary": (
                    f"Seed {seed}. Dwell {float(cue.dwell_quarters[0]):g}q on a compressed "
                    f"{row['state_count']}-state graph (expanded would be {row['expanded_state_count']} states). "
                    f"Exact cuts: {row['exact']}; p(true onset)={row['prob_true_onset']:.3f}."
                ),
                "variants": variants,
                "assets": assets,
                "trace": f"{wid}/flat_compressed_trace.json",
                "cut_ticks": row["cut_ticks"],
                "reference_cuts": targets["tempo"],
            }
        save_json(output / "demos.json", demos)
        cards = []
        for wid, demo in sorted(demos.items()):
            rows_html = "".join(
                f"<tr><td>{escape(name)}</td><td><audio controls preload='none' src='{escape(media['audio'])}'></audio> "
                f"<a href='{escape(media['midi'])}'>MIDI</a></td></tr>"
                for name, media in demo["variants"].items()
            )
            cards.append(
                f"<article><h2>{escape(demo['title'])}</h2>"
                f"<p>{escape(demo['attribution'])}</p><p>{escape(demo['summary'])}</p>"
                f"<table><tbody>{rows_html}</tbody></table></article>"
            )
        html = (
            "<!doctype html><html lang='en'><meta charset='utf-8'><title>Long-dwell compressed inference</title>"
            "<style>body{font:15px system-ui;max-width:900px;margin:2rem auto;padding:0 1rem}"
            "article{border-top:2px solid #14746f;margin:1.5rem 0;padding-top:.5rem}"
            "td{padding:.35rem .5rem;border-bottom:1px solid #d8e4e1}</style>"
            "<h1>Long-dwell compressed RxInfer transcription</h1>"
            + "".join(cards) + "</html>"
        )
        (output / "listen.html").write_text(html, encoding="utf-8")
    print(f"Done: {len(jobs)} native RxInfer chains; max FB error={max_err:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=parse_seeds, default=(11, 29, 47))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--write-freeze", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--midi-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.seeds, args.freeze, args.development, args.preflight, args.write_freeze, args.midi_only)


if __name__ == "__main__":
    main()
