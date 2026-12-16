"""Exploratory, matched-label intervention diagnostics. Requires a trusted domain checkout."""

from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys


# Each row names a nuisance parameter, its alternative and a mechanistic question.
# In both contexts every unlisted parameter retains its stress value.
DESIGNS = {
    "01.primary": (
        "quorum_high",
        5,
        "Does reducing the high quorum by one scout make earlier departures consequential?",
    ),
    "01.second": (
        "retention",
        0.9,
        "Does longer memory blunt the benefit of extra sampling after turnover?",
    ),
    "02.primary": (
        "audit_price",
        0.0,
        "Does faster audit delivery matter when the audit is free?",
    ),
    "02.second": (
        "policy_publish_negative",
        0.9,
        "Does a policy assuming nearly complete disclosure survive selective reporting?",
    ),
    "03.primary": (
        "stale_rate",
        0.25,
        "Do additional repair attempts still help when cached diagnostics remain current more often?",
    ),
    "03.second": (
        "edge_rate",
        0.95,
        "Does a denser dependency graph amplify sensitivity to missing links?",
    ),
    "04.primary": (
        "late_delay",
        2,
        "Does restoring cues matter when delayed cues arrive after only two beats?",
    ),
    "04.second": (
        "retention",
        0.93,
        "Do cleaner notes still help when older harmony has more weight?",
    ),
    "05.primary": (
        "persistence",
        0.92,
        "Does shorter lead time become valuable when demand regimes last longer?",
    ),
    "05.second": (
        "capacity",
        8,
        "Does one extra inventory slot unlock a different substitution order?",
    ),
    "06.primary": (
        "capacity",
        1,
        "Does allowing just one exposure reveal a scheduling difference?",
    ),
    "06.second": (
        "rapid_efficiency",
        0.7,
        "Can broader faint follow-up compensate for class-dependent detection?",
    ),
    "07.primary": (
        "removal",
        2,
        "Does contact density matter as much after losing fewer active workers?",
    ),
    "07.second": (
        "probe_noise",
        0.25,
        "Does faster trail decay matter when private inspections are less reliable?",
    ),
    "08.primary": (
        "model_compliance",
        0.22,
        "Does calibrating assumed compliance change the value of a better audit?",
    ),
    "08.second": (
        "first_stage",
        0.22,
        "Does a stronger encouragement contrast change sensitivity to outcome confounding?",
    ),
    "09.primary": (
        "message_accuracy",
        0.55,
        "Does greater successor capacity still help when the service forecast is unreliable?",
    ),
    "09.second": (
        "through",
        0,
        "Does lower demand favor holding when there are no initial through riders?",
    ),
    "10.primary": (
        "assumed_accuracy",
        0.64,
        "Does a less confident retrieval rule still exploit more accurate clues?",
    ),
    "10.second": (
        "withheld_rate",
        0.0,
        "Does eliminating delay suffice when every notice is released?",
    ),
}


# SHA256 of concatenated binary SHA256 digests for protocol, draw and public rows.
# The fixed commitments prevent silent relabeling of the exploratory sample.
ANCHORS = {
    "01.primary": "987b110bdbcd8e047d7f5cbe0cc25664377cfb9520e36fc8dcff98f9a269d510",
    "01.second": "3ccb955804b37b68c12e92a969613e55fe66dd5371f71353e4ba19066905af27",
    "02.primary": "c22c1fb74eb839a20273e3bacd431eb31a8b518d89a413dee306a18f3807276a",
    "02.second": "979adeeb48070134069ef7e42fb23ca02fef5ec4dda932336ca82327ae3b6669",
    "03.primary": "6b2beaa847d0d403f6ca8a6f3c2275144bea2725c82fc9e4e8483dc1d0eda9d6",
    "03.second": "095f779b516adf24cf3343cfe5527bdf473b6eb5c43754115bde117df9d6fa57",
    "04.primary": "ea5aa7787fc05c79bc98ac05fe7769142965343fbc7c93e7a1a3a6b60017532c",
    "04.second": "eaa032a54f6077c56fac7353dcac35550a91b6c0cd21e591ff1848a7b7821274",
    "05.primary": "3f449a7a20156b607997fec441c57886cce416f7b8cf7c2e087f97f374d75e5e",
    "05.second": "a06514d45249a14604d49032474105cc85dcebb226916b54bcd226836dca28e8",
    "06.primary": "ea21658910777a3e621258944fa5250206cf92f89a54aabb9182ca7e99a392f5",
    "06.second": "9d4011760f78a71c7fa86c9395b143da4782e15c6639e41ee64d6d162f332119",
    "07.primary": "d68c20888a0552f04b89898eb721bd91fa9137f05684acdb7403d58fc31b736a",
    "07.second": "63cd2773750caf1257855fb2a0d2eeb289be37485432309875b3aee0e096210d",
    "08.primary": "754f6f281f6915946e6020790c43ae30fd78e4e94e9ae51de4c91686a3139cfe",
    "08.second": "1b731af39fa9a060e4b3d2b61fe6322978dd3423595c5c90ab5f717b783d1906",
    "09.primary": "3d1ebf5534469c8d4b7b274ddb7f1be3a327b4a40c6066573fac32cba69bf18e",
    "09.second": "84df9f5b5733b36ca74ad69c35aee3e180592645b85e2c6e194bd7723fff7ee5",
    "10.primary": "c13c5d0a0e3b6ec5f8728545a50587ba47f515535d7fe7681da98e0e3cf1ca16",
    "10.second": "b2f98c41769f366c7d3d629f6452b72db4d5aa8ec44ed0446a0e023cee290961",
}


def check_anchor(files, expected):
    observed = sha256(
        b"".join(sha256(f.read_bytes()).digest() for f in files)
    ).hexdigest()
    require(observed == expected, "historical protocol, draw or evidence differs")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def canonical(obj):
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def levels(start, stop):
    """All intermediate counts for integer controls. Quartiles for continuous controls."""
    require(
        type(start) is type(stop)
        and type(start) in (int, float)
        and math.isfinite(start)
        and math.isfinite(stop)
        and start != stop,
        "controls must have distinct finite endpoints of the same type",
    )
    if type(start) is int:
        step = 1 if start < stop else -1
        return list(range(start, stop + step, step))
    a, b = Fraction(str(start)), Fraction(str(stop))
    values = [float(a + (b - a) * i / 4) for i in range(5)]
    require(len(set(values)) == 5, "collapsed grid")
    return values


@dataclass(frozen=True)
class Row:
    seed: int
    world: str
    inputs: str
    actions: tuple
    scores: tuple
    gain: float


def estimate(xs):
    """Summarize across labels only, never across design cells."""
    require(len(xs) > 1 and all(math.isfinite(x) for x in xs), "invalid sample")
    return [statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))]


def paired(after, before):
    require(
        len(after) == len(before)
        and len(after) == len({r.seed for r in after})
        and all(a.seed == b.seed for a, b in zip(after, before)),
        "label drift",
    )
    return [a.gain - b.gain for a, b in zip(after, before)]


def changes(after, before):
    delta = paired(after, before)
    counts = Counter()
    for a, b in zip(after, before):
        output = a.actions != b.actions
        score = a.scores != b.scores
        counts.update(
            {
                "world": a.world != b.world,
                "observation": a.inputs != b.inputs,
                "output": output,
                "score": score,
                "gain": a.gain != b.gain,
                "output_without_score": output and not score,
                "score_without_output": score and not output,
                "score_without_gain": score and a.gain == b.gain,
                "strict_rank_flip": (a.gain > 0 > b.gain) or (a.gain < 0 < b.gain),
            }
        )
    return {"changed": dict(counts), "delta": estimate(delta)}


def interaction(grid):
    """Difference between paired endpoint changes in the two contexts."""
    d0, d1 = [paired(curve[-1], curve[0]) for curve in grid]
    paired(grid[0][0], grid[1][0])
    return estimate([b - a for a, b in zip(d0, d1, strict=True)])


def finite_support(sid, op, validation, params):
    """Enumerate bounded domains. This is independent of any sampled frequency."""
    if sid == "02.primary":
        risk = validation._risk(op, params)
        return {
            "law": "weighted_population",
            "paths": 64,
            "utility": risk,
            "gain": risk[op.SPEC["proposal"]] - risk[op.SPEC["baseline"]],
        }
    if sid == "05.primary":
        # Each policy may inspect at most one snapshot. The report is marginally
        # uniform. Propagate its conditional state law to the deadline, summing
        # costs over both reports and both terminal states exactly as fractions.
        rho = Fraction(str(params["persistence"]))
        acc = Fraction(str(params["accuracy"]))
        costs, purchases = [], []
        for arm in ("baseline", "proposal"):
            expected = Fraction()
            purchase = []
            for bit in (0, 1):
                obs = op.observe({"signals": [bit] * (params["due"] + 1)}, params)
                decision = op.decide(obs, params, op.SPEC[arm])
                snapshot = decision["purchase"]
                purchase.append(snapshot)
                q = Fraction(1, 2)
                if snapshot is not None:
                    q = acc if bit else 1 - acc
                    for _ in range(params["due"] - snapshot):
                        q = q * rho + (1 - q) * (1 - rho)
                for hidden, mass in enumerate((1 - q, q)):
                    loss = validation.score({"regimes": [hidden]}, decision, params)[
                        "score"
                    ]
                    expected += mass * Fraction(str(loss)) / 2
            require(purchase[0] == purchase[1], "purchase depends on unopened report")
            purchases.append(purchase[0])
            costs.append(expected)
        return {
            "law": "binary_report",
            "snapshots": purchases,
            "cost": list(map(float, costs)),
            "gain": float(costs[0] - costs[1]),
        }
    if sid == "05.second":
        return {
            "law": "reachable_order_pairs",
            "unequal_states": validation._reachable(op, params),
        }
    if sid == "06.primary":
        return {"law": "weather_and_photometry", **validation._enumerate(op, params)}
    return None


def run(repo, key, smoke=False):
    # Use a fresh isolated interpreter per study to avoid sibling import collisions.
    sys.path[:0] = [str(repo / "public_core"), str(repo / "vendor"), str(repo)]
    from gnn_round import experiment as exp
    from gnn_execute import study
    from gnn_research.validation import load

    require(
        Path(exp.__file__).resolve() == repo / "public_core/gnn_round/experiment.py"
        and Path(study.__file__).resolve() == repo / "public_core/gnn_execute/study.py",
        "mixed checkout",
    )
    plan, op = study.admit(repo, key)
    reg, seeds = exp.draw(repo, key)
    slot = repo / "studies" / key
    sid = reg["study"]
    ledger = repo / "evidence" / f"public-{key}.json"
    check_anchor(
        [slot / "protocol.json", slot / "public-draw.json", ledger], ANCHORS[sid]
    )
    old = exp.read(ledger)
    draw = exp.read(slot / "public-draw.json")
    require(
        old["study"] == sid
        and old["protocol"] == draw["protocol"]
        and old["labels"] == draw["labels"] == digest(seeds),
        "wrong evidence",
    )
    require(len(seeds) == len(set(seeds)) == reg["n"] == 512, "label count")
    if smoke:
        seeds = seeds[:4]
    control = reg["intervention"]
    axis = control["factor"]
    points = levels(control["stress"], control["restored"])
    params = plan["parameters"] | plan["settings"]["stress"]
    nuisance, alt, question = DESIGNS[sid]
    require(
        nuisance != axis and params[nuisance] != alt and params[axis] == points[0],
        "invalid nuisance",
    )
    validation = load(slot / "validation.py")
    model = exp.Model(op, validation)
    generate = model.generate

    def trace(seed, p):
        state = generate(seed, p)
        model.world_digest = digest(state)
        return state

    model.generate = trace
    arms = [reg["baseline"], reg["proposal"]]
    require(
        reg["direction"] in ("min", "max")
        and all(
            reg[k] == op.SPEC[k] for k in ("baseline", "proposal", "unit", "direction")
        ),
        "arm drift",
    )

    def evaluate(value, context, endpoint):
        rows = []
        if endpoint:
            reference = old["phases"][endpoint]["rows"]
            require(len(reference) == 512, "truncated endpoint")
        for i, seed in enumerate(seeds):
            record = study.world(
                plan, model, "stress", seed, {axis: value, nuisance: context}
            )
            pair = [record["arms"][a] for a in arms]
            scores = [r["score"] for r in pair]
            actions = [r["action"] for r in pair]
            gain = exp.gain(*scores, reg["direction"])
            if endpoint:
                replay = dict(
                    seed=seed,
                    inputs=record["inputs"],
                    scores=scores,
                    actions=actions,
                    gain=gain,
                    changed=actions[0] != actions[1],
                    recoveries=[r["recovery"] for r in pair],
                    recovery=pair[1]["recovery"] - pair[0]["recovery"],
                )
                require(replay == reference[i], f"{sid} {endpoint} row {i} differs")
            rows.append(
                Row(
                    seed,
                    model.world_digest,
                    record["inputs"],
                    tuple(actions),
                    tuple(scores),
                    gain,
                )
            )
        return rows

    grid, cells = [], []
    for j, context in enumerate([params[nuisance], alt]):
        grid.append([])
        for i, value in enumerate(points):
            endpoint = (
                {points[0]: "stress", points[-1]: "restored"}.get(value)
                if not j
                else None
            )
            rows = evaluate(value, context, endpoint)
            grid[j].append(rows)
            cells.append(
                {
                    "value": value,
                    "context": context,
                    "gain": estimate([r.gain for r in rows]),
                    "arms_differ": sum(r.actions[0] != r.actions[1] for r in rows),
                    "decisive": sum(r.gain != 0 for r in rows),
                    "within_context": changes(rows, grid[j][0]),
                    "between_contexts": changes(rows, grid[0][i]) if j else None,
                    "rows_sha256": digest([vars(r) for r in rows]),
                }
            )
            if not smoke:
                law = finite_support(
                    sid, op, validation, params | {axis: value, nuisance: context}
                )
                if law is not None:
                    cells[-1]["finite_support"] = law
                    if law.get("unequal_states") == 0 or law.get("distinct") == 0:
                        require(
                            cells[-1]["arms_differ"] == 0,
                            "finite support conflicts with sample",
                        )
    return dict(
        schema="gnn-exploratory-sensitivity/v1",
        exploratory=True,
        smoke=smoke,
        study=sid,
        labels=digest(seeds),
        n=len(seeds),
        arms=arms,
        unit=reg["unit"],
        direction=reg["direction"],
        protocol=draw["protocol"],
        registration=draw["commit"],
        factor=axis,
        levels=points,
        nuisance=nuisance,
        contexts=[params[nuisance], alt],
        question=question,
        cells=cells,
        interaction=interaction(grid),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("key", choices=("primary", "second"))
    parser.add_argument(
        "--smoke", action="store_true", help="use the first four existing labels only"
    )
    parser.add_argument(
        "--check", type=Path, help="recompute and compare a retained result"
    )
    args = parser.parse_args()
    result = run(args.repo.resolve(), args.key, args.smoke)
    data = (
        json.dumps(
            result, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )
    if args.check:
        require(args.check.read_bytes() == data.encode(), "retained evidence differs")
        print(f"Verified {result['study']} on {result['n']} existing labels")
    else:
        sys.stdout.buffer.write(data.encode())


if __name__ == "__main__":
    main()
