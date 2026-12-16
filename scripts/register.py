"""Expose input and measured values to the Template evidence registry."""

import json
from hashlib import sha256
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
out = BASE / "data"
out.mkdir(exist_ok=True, parents=True)
pilot = BASE / "evidence/pilot.json"
p = json.loads(pilot.read_text())
import sys
sys.path.insert(0, str(BASE / "vendor"))
from gnn_research.registration import register, comparisons
record = register(BASE, ['evidence/pilot.json', 'evidence/robustness.json', 'evidence/model-study.json', 'evidence/generative.json', 'evidence/extension.json', 'evidence/integration.json', 'evidence/domain-check.json', 'evidence/report-market.json', 'evidence/acquisition.json', 'evidence/fixture-status.json', 'fixtures/small.json', 'models/acquisition-reader.json', 'tests/expected.json', 'models/record.json', 'cases.json', 'later.json', 'registry.json', 'domain.json', 'registry-v2.json'])
record["paired_studies"] = comparisons(BASE)
if record["paired_studies"]:
    record["interval_multiplier"] = 1.96
    for key, design in record["paired_studies"].items():
        from itertools import chain
        trial = json.loads((BASE/"evidence"/(key+".json")).read_bytes())
        spec = json.loads((BASE/"studies"/key/"design.json").read_bytes())
        a, b = spec["baseline"], spec["proposal"]
        for phase, stats in design["phases"].items():
            rows_ = trial["phases"][phase]["rows"]
            stats["different_decisions"] = sum(x["arms"][a]["action"] != x["arms"][b]["action"] for x in rows_)
            stats["printed"] = [float(format(v, ".4g")) for v in (stats["delta"], stats["se"], *chain(*(m.values() for m in stats["means"].values())))]



# Derived comparisons have their own quantity names and trace back to the extension rows.
extension = json.loads((BASE / "evidence/extension.json").read_bytes())
details = record["extension_summary"] = {}

details["last_read_margin_exponent"] = -14  # scripts/acquisition.py, price

details["percentile_interval_coverage"] = 0.95  # 2.5 and 97.5 percentiles

if "evidence/report-market.json" in record["inputs"]:
    record["report_display"] = {
        k: {
            "discount": round(v["discount_nats"], 5),
            "stale_discount": round(v["stale_discount_nats"], 5),
            "benefit": round(v["calibrated_max_fee_nats"], 5),
            "regret": round(-v["stale_max_fee_nats"], 5),
            "extra_error": round(v["extra_error_decimal"], 5),
        }
        for k, v in record["inputs"]["evidence/report-market.json"]["data"]["scenarios"].items()
    }
# Convert world means to totals and proportions to points for printed tables.
g = record["inputs"]["evidence/generative.json"]["data"]
record["paired_estimates"] = {}
for phase, group in g["phases"].items():
    n = group["n"]
    stats = dict(group["scores"], **{"recovery_"+k:v for k,v in group["recovery"].items()}, paired=group["contrast"])
    result = record["paired_estimates"][phase] = {}
    for name, item in stats.items():
        result[name] = {"total": round(n*item["mean"], 7), "absolute_mean": abs(item["mean"]), "points": 100*item["mean"],
                        "se_points": 100*item["se"] if item["se"] is not None else None}
    chosen = group["scores"][g["spec"]["proposal"]]["mean"]
    result["relative_to_proposal"] = {k:chosen-v["mean"] for k,v in group["scores"].items()}
record["allocated_seed_endpoints"] = [1000,1063,50000,50127]
# Measured scalar outcomes and additional paired comparisons for publication.
from statistics import fmean, stdev
from math import sqrt
measure = record["paired_ledger"] = {}
records = [json.loads(row) for row in (BASE / "evidence/evaluator.jsonl").read_bytes().splitlines()]
for phase in ("development","heldout"):
    rows = [row for row in records if row["phase"]==phase]
    group = measure[phase] = {}
    if "outcomes" in rows[0]["truth"]:
        for arm, attrs in rows[0]["truth"]["outcomes"].items():
            group[arm] = {key:fmean(x["truth"]["outcomes"][arm][key] for x in rows)
                          for key,v in attrs.items() if type(v) in (int, float)
                          and all(type(x["truth"]["outcomes"][arm][key]) in (int,float) for x in rows)}
    for key in ("scores","recovery"):
        for arm in rows[0][key]:
            diff = [x[key][g["spec"]["proposal"]]-x[key][arm] for x in rows
                    if g["spec"]["proposal"] in x[key]]
            if diff:
                group[key+"_"+arm] = dict(mean=fmean(diff),magnitude=abs(fmean(diff)),
                                          se=stdev(diff)/sqrt(len(diff)) if len(diff)>1 else None)
record["pilot_innovation_ms"]=[-2,2]
# Rounded table values are derived from the separately retained full-precision fits.
posteriors = json.loads((BASE / "evidence/inference.json").read_bytes())
record["printed_inference"] = {
    key: [float(format(x, ".4g")) for x in (
        row["phases"]["mechanism"]["predictive"][0],
        row["phases"]["stress"]["predictive"][0],
        row["shift"]["mean"][0], row["shift"]["sd"][0])]
    for key, row in posteriors.items()
}
record["public_round"] = json.loads((BASE / "evidence/public-summary.json").read_bytes())
record["design_counts"] = [512, 10240, 20480, 40]
record["prospective_tables"] = {}
for name, study in record["public_round"]["studies"].items():
    contrasts = [study["shift"], study["restoration"]]
    for phase in study["phases"].values():
        contrasts += [phase["gain"], phase["recovery"]]
    record["prospective_tables"][name] = [float(format(x,".4g")) for values in contrasts for x in values]
for f in sorted((BASE / "studies").glob("*/protocol.json")):
    record["inputs"][str(f.relative_to(BASE))] = {"sha256": sha256(f.read_bytes()).hexdigest(),"data":json.loads(f.read_bytes())}
record["exploratory_sources"] = {
    str(f.relative_to(BASE)): {"sha256": sha256(f.read_bytes()).hexdigest(), "data": json.loads(f.read_bytes())}
    for f in sorted((BASE / "exploratory").glob("*.json"))
}
record["sensitivity_design"] = [180,92160,512,60,40,50,47,366,12,7,6,1e-19]
(out / "measurements.json").write_text(json.dumps(record,sort_keys=True,allow_nan=False,indent=2)+"\n")
