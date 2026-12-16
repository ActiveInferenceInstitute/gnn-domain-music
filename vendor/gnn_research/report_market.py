"""Compare a final report with a degraded copy at an explicitly named belief.

The first two report labels are exchangeable by a known symmetric channel.
A third label, if present, passes unchanged. The ticket calculation is exact
for the stated rational inputs. Logarithms use double precision and a separate
posterior cross-entropy check. No domain outcomes enter this finite control.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from .integration import authenticate, channel, require
from fep_formal.methods.probes import (
    check_channel_garbling,
    check_channel_separation,
    extended_kl,
    finite_channel_decision_value,
    find_channel_garbling,
)


def rational(x):
    require(
        not isinstance(x, bool) and isinstance(x, (int, float, Q)), "Probability type"
    )
    require(0 <= x <= 1, "Probability outside unit interval")
    if isinstance(x, (Q, int)):
        return Q(x)
    # Float inputs come from serialized decimal probabilities and subtraction.
    # Reject endpoint collapse, including loss of the complementary event.
    q = Q(x).limit_denominator(10**7)
    require(
        abs(float(q) - float(x)) < 1e-13
        and (x == 0) == (q == 0)
        and (x == 1) == (q == 1),
        "Rational approximation changed support",
    )
    return q


def tickets(rows):
    step = math.lcm(*(x.denominator for row in rows for x in row))
    return [[int(x * step) for x in row] for row in rows]


def decode_loss(state_weights, matrix, decoder):
    total = []
    for state, mass in enumerate(state_weights):
        for y, prob in enumerate(matrix[state]):
            if mass * prob:
                require(
                    decoder[y] is not None and decoder[y][state] > 0, "Decoder support"
                )
                total.append(-float(mass * prob) * math.log(decoder[y][state]))
    return math.fsum(total)


def comparison(initial, raw, fraction=Q(1, 4)):
    p = rational(initial)
    require(0 < p < 1, "Use a nondegenerate prior")
    weights = [p, 1 - p]
    K = [[rational(x) for x in row] for row in raw]
    require(
        len(K) == 2 and len(K[0]) in (2, 3),
        "Expected two states and two or three outcomes",
    )
    dim = len(K[0])
    require(all(len(row) == dim and sum(row) == 1 for row in K), "Channel row")
    eps = rational(fraction)
    G = [[1 - eps, eps], [eps, 1 - eps]]
    if dim == 3:
        G = [row + [Q(0)] for row in G] + [[Q(0), Q(0), Q(1)]]
    C = [
        [
            sum(a * b for a, b in zip(row, col, strict=True))
            for col in zip(*G, strict=True)
        ]
        for row in K
    ]
    source, target, transform = map(tickets, (K, C, G))
    require(
        check_channel_garbling(source, target, transform).matches, "Forward witness"
    )
    reverse = find_channel_garbling(target, source)
    witness = None
    if reverse.feasible:
        require(
            check_channel_garbling(target, source, reverse.postprocessor).matches,
            "Reverse witness",
        )
    else:
        require(reverse.separation is not None, "No separating payoff")
        cert = check_channel_separation(target, source, reverse.separation.payoffs)
        require(cert.separates, "Payoff fails to separate")
        witness = dict(
            payoff=cert.payoffs,
            target=str(cert.target_score),
            upper_bound=str(cert.source_bound),
        )
    # A fixed zero-one decision can be indifferent even when a separating payoff exists.
    joint = tickets(
        [
            [w * x for w, x in zip(weights, col, strict=True)]
            for col in zip(*K, strict=True)
        ]
    )
    decision = finite_channel_decision_value(joint, [[0, 1], [1, 0]], transform)
    exact_error = lambda a: sum(
        min(weights[i] * a[i][y] for i in range(2)) for y in range(dim)
    )
    require(decision.channel_risk == exact_error(C), "Coarse error")
    require(
        decision.refinement_gain == exact_error(C) - exact_error(K) >= 0,
        "Risk ordering",
    )

    def info(a):
        return channel(list(map(float, weights)), [list(map(float, row)) for row in a])

    fine, coarse = info(K), info(C)
    loss = decode_loss(weights, K, fine["posterior"])
    opt = decode_loss(weights, C, coarse["posterior"])
    stale = decode_loss(weights, C, fine["posterior"])
    penalty = math.fsum(
        mass * extended_kl(b, d)
        for mass, b, d in zip(
            coarse["predictive"], coarse["posterior"], fine["posterior"], strict=True
        )
        if mass
    )
    gap = fine["information_nats"] - coarse["information_nats"]
    require(gap >= -1e-12 and abs(opt - loss - gap) < 1e-12, "Bayes gap")
    require(
        penalty >= -1e-12 and abs(stale - loss - (gap + penalty)) < 1e-12, "Decoder gap"
    )
    return dict(
        prior=str(p),
        swap=str(eps),
        information_nats=round(fine["information_nats"], 12),
        calibrated_max_fee_nats=round(coarse["information_nats"], 12),
        stale_max_fee_nats=round(coarse["information_nats"] - penalty, 12),
        fine=source,
        transformed=target,
        postprocessor=transform,
        recoverable=reverse.feasible,
        separation=witness,
        fine_error=str(exact_error(K)),
        coarse_error=str(exact_error(C)),
        extra_error=str(decision.refinement_gain),
        extra_error_decimal=round(float(decision.refinement_gain), 12),
        discount_nats=round(opt - loss, 12),
        decoder_penalty_nats=round(stale - opt, 12),
        stale_discount_nats=round(stale - loss, 12),
    )


def measure():
    authenticate()
    source = ROOT / "evidence/acquisition.json"
    tests = {}
    if source.exists():
        a = json.loads(source.read_bytes())
        d = rational(a["initial_belief"])
        t0, t1 = map(rational, a["transition"])
        predicted = d * t0 + (1 - d) * t1
        branches = [
            b
            for x in a["sweep"]
            for act in x["options"]
            for b in act["branches"]
            if b["index"] == -1
        ]
        require(
            len(branches) == len(a["sweep"])
            and all(abs(float(predicted) - b["predicted"]) < 1e-12 for b in branches),
            "Skip transition",
        )
        tests["skip_early"] = comparison(predicted, a["last_channel"])
        tests["no_corruption"] = comparison(predicted, a["last_channel"], Q(0))
        tests["labels_permuted"] = comparison(predicted, a["last_channel"], Q(1))
        tests["randomized"] = comparison(predicted, a["last_channel"], Q(1, 2))
        require(
            tests["labels_permuted"]["recoverable"]
            and tests["no_corruption"]["discount_nats"] == 0,
            "Control",
        )
    else:
        source = ROOT / "cases.json"
        for name, case in json.loads(source.read_bytes()).items():
            p = case["parameters"]
            if "emission_yes" in p:
                tests[name] = comparison(
                    p["prior_yes"],
                    [[q, 1 - q] for q in (p["emission_yes"], p["emission_no"])],
                )
        require(len(tests) == 7, "Passive channel coverage")
    return dict(
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scenarios=tests,
        price_unit="nats",
        classification_unit="probability of error",
        scope="Binary terminal prediction under a fixed prior, comparing the original report, the transformed report and skipping both.",
    )


if __name__ == "__main__":
    record = measure()
    (ROOT / "evidence/report-market.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
