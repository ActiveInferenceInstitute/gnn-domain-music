"""Matched ensemble period forecasts under independent delay, loss and tempo shocks."""

from itertools import product
from random import Random
from statistics import mean

SPEC = dict(
    name="Tempo forecasting under delayed and missing cues",
    question="Does emission-aware cue weighting improve period forecasts across delay, cue loss and tempo shocks?",
    unit="milliseconds of next beat period error",
    direction="min",
    baseline="delivery_recency",
    proposal="emission_recency",
    latent="beat_period",
    observation="period_reports",
    action="period_forecast",
    mechanism="Discount a delivered cue by elapsed beats since its emission instead of its delivery.",
    stress="Cross long delays, cue loss and abrupt tempo changes independently.",
    recovery="Mean absolute next-period error for six forecasts targeting the post-checkpoint beats.",
    limitation="A shared external pulse and period cues model forecasting rather than closed-loop synchronization.",
    parameters=dict(beats=32, shock_beat=13, nominal=500, shock=55, drift=3.0,
                    jitter=15.0, late_delay=5, cue_loss=0.42, decay=0.65, prior_weight=0.24),
    settings=dict(development=dict(late_delay=3, cue_loss=0.27, shock=42),
                  mechanism=dict(late_delay=5, cue_loss=0.42, shock=55),
                  stress=dict(late_delay=7, cue_loss=0.60, shock=75)),
)


def generate(seed, p):
    rng = Random(seed)
    sign = rng.choice((-1, 1))
    base, cue_draws = [], []
    period = p["nominal"]
    for _ in range(p["beats"]):
        period += rng.uniform(-p["drift"], p["drift"])
        base.append(period)
        cue_draws.append([(rng.random(), rng.random(), rng.gauss(0, p["jitter"])) for _ in range(3)])

    conditions = []
    for delay, loss, shock in product((0, p["late_delay"]), (0, p["cue_loss"]), (0, p["shock"])):
        periods = [value + (sign * shock if tick >= p["shock_beat"] else 0)
                   for tick, value in enumerate(base)]
        deliveries = [[] for _ in periods[:-1]]
        for emission, (value, draws) in enumerate(zip(periods, cue_draws, strict=True)):
            for latency, received, noise in draws:
                arrival = emission + int(latency * (delay + 1))
                if loss <= received and arrival < len(deliveries):
                    deliveries[arrival].append({"emission": emission, "period": value + noise})
        conditions.append(dict(beat_period=periods, period_reports=deliveries))
    return {"conditions": conditions}


def observe(world, p):
    return {"conditions": [case["period_reports"] for case in world["conditions"]]}


def decide(obs, p, arm):
    forecasts = []
    for stream in obs["conditions"]:
        issued, known = [], []
        for beat, reports in enumerate(stream):
            for report in reports:
                timestamp = report["emission"] if arm == "emission_recency" else beat
                known.append((timestamp, report["period"]))
            weighted = [(p["decay"] ** (beat - stamp), period) for stamp, period in known]
            prior = issued[-1] if issued else p["nominal"]
            numerator = p["prior_weight"] * prior + sum(weight * period for weight, period in weighted)
            issued.append(numerator / (p["prior_weight"] + sum(weight for weight, _ in weighted)))
        forecasts.append(issued)
    return {"period_forecast": forecasts}


def score(world, decision, p):
    errors, early = [], []
    for case, issued in zip(world["conditions"], decision["period_forecast"], strict=True):
        residual = [abs(target - forecast)
                    for target, forecast in zip(case["beat_period"][1:], issued, strict=True)]
        errors.extend(residual)
        start = p["shock_beat"] - 1
        early.extend(residual[start:start + 6])
    return dict(score=mean(errors), recovery=mean(early or errors))
