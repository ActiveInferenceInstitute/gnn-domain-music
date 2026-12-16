"""Solve and independently score every two-opportunity sensing policy.

The terminal score is expected log loss in nats plus expected observation cost.
Skipped reads give no observation. An unavailable report is an observed outcome.
"""
from itertools import product
from hashlib import sha256
from math import fsum, log, isfinite
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from reference import read_model  # noqa: E402


def entropy(p):
    if not 0 <= p <= 1:
        raise ValueError("Beliefs must be probabilities")
    return -fsum(x * log(x) for x in (p, 1 - p) if x)


def channels(p):
    """Return first/last observation laws by state and transition to state zero."""
    if "copy_probability" not in p:
        sensor = [(x, 1-x) for x in (p["emission_yes"], p["emission_no"])]
        return sensor, sensor, (p["stay_yes"], p["enter_yes"])
    def law(action):
        rho = p["copy_probability"] if action == "repeat" else 0
        m = p[action + "_missing"]
        available = (1 - rho) * (1 - m)
        return [(rho + available*x, available*(1-x), (1-rho)*m)
                for x in (p[action+"_yes"], p[action+"_no"])]
    return law("repeat"), law("fresh"), (1, 0)


def outcomes(q, sensor):
    """Yield observation index, marginal mass and posterior. Omit impossible paths."""
    for index, (a, b) in enumerate(zip(*sensor, strict=True)):
        mass = q*a + (1-q)*b
        if mass:
            yield index, mass, q*a/mass


def price(q, first, last, transition, costs):
    """Bellman recursion with a read-or-skip choice at each time."""
    entropy(q)
    if any(not isfinite(x) or x < 0 for x in costs) or len(costs) != 2:
        raise ValueError("Two nonnegative read costs required")
    for sensor in (first, last):
        if len(sensor) != 2 or len(sensor[0]) != len(sensor[1]):
            raise ValueError("Two states must share the outcome scale")
        for law in sensor:
            if any(not 0 <= x <= 1 for x in law) or abs(fsum(law)-1) > 1e-12:
                raise ValueError("Observation row is not stochastic")
    if len(transition) != 2 or any(not 0 <= x <= 1 for x in transition):
        raise ValueError("Invalid transition")
    choices = []
    for buy in (False, True):
        paths = list(outcomes(q, first)) if buy else [(-1, 1, q)]
        branches = []
        for i, mass, posterior in paths:
            pred = posterior*transition[0]+(1-posterior)*transition[1]
            skip = entropy(pred)
            read = costs[1] + fsum(w*entropy(b) for _, w, b in outcomes(pred, last))
            branches.append(dict(index=i, mass=mass, predicted=pred, skip=skip,
                                 read=read, buy_last=read < skip-1e-14))
        total = costs[0]*buy + fsum(b["mass"]*b["read" if b["buy_last"] else "skip"]
                                     for b in branches)
        choices.append(dict(buy_first=buy, branches=branches, risk=total))
    winner = min(choices, key=lambda row: round(row["risk"], 13))
    return winner, choices


def enumerate_risks(q, first, last, transition, costs):
    """Direct latent trajectory enumeration without calling the filtering recursion."""
    result = []
    for early in (False, True):
        size = len(first[0]) if early else 1
        for policy in product((False, True), repeat=size):
            atoms = {}
            fee = costs[0]*early
            for s, start in enumerate((q, 1-q)):
                for i, a in enumerate(first[s] if early else (1,)):
                    fee += start*a*costs[1]*policy[i]
                    for t, move in enumerate((transition[s], 1-transition[s])):
                        for j, b in enumerate(last[t] if policy[i] else (1,)):
                            atoms.setdefault((i, j), [0., 0.])[t] += start*a*move*b
            total = fsum(fsum(v) for v in atoms.values())
            if abs(total-1) > 1e-12:
                raise ValueError("Path mass error")
            loss = -fsum(x*log(x/fsum(v)) for v in atoms.values() for x in v if x)
            result.append(dict(early=early, late=policy, fixed=len(set(policy)) == 1,
                               loss=loss, fee=fee, risk=loss+fee))
    return result


def recompute():
    model = read_model()
    p = model["parameters"]
    q = p["prior_yes"]
    first, last, transition = channels(p)
    costs = ((p["repeat_cost"], p["fresh_cost"]) if "copy_probability" in p
             else (0.05, 0.05))
    rows = []
    for scale in (0, 0.5, 1, 2, 4, 8):
        fees = [x*scale for x in costs]
        best, options = price(q, first, last, transition, fees)
        plans = enumerate_risks(q, first, last, transition, fees)
        fixed = min(x["risk"] for x in plans if x["fixed"])
        exact = min(x["risk"] for x in plans)
        if abs(best["risk"]-exact) > 1e-12:
            raise ValueError("Policy enumeration disagrees with backward induction")
        rows.append(dict(scale=scale, costs=fees, best=best, options=options, plans=plans,
                         fixed_risk=fixed, saving=round(fixed-exact, 12)))
    peak = max(rows, key=lambda row: row["saving"])
    source = ROOT/"models/acquisition.gnn.md"
    if json.loads((ROOT/"models/acquisition-reader.json").read_bytes())["source_sha256"] != sha256(source.read_bytes()).hexdigest():
        raise ValueError("Stale acquisition model")
    result = dict(case=model["case"], source_sha256=model["sha256"],
                  extension_sha256=sha256(source.read_bytes()).hexdigest(),
                  unit="expected terminal log loss plus observation fees in nats",
                  base_costs=costs, initial_belief=q, transition=transition,
                  first_channel=first, last_channel=last, sweep=rows,
                  plan_count=len(plans), peak_saving=peak["saving"], peak_scale=peak["scale"])
    return (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


if __name__ == "__main__":
    (ROOT / "evidence/acquisition.json").write_bytes(recompute())
