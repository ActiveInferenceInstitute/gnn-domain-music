"""Potential cue times, latency censoring and a recursive sufficient-statistic check."""
from itertools import accumulate
from random import Random
from statistics import fmean


def generate(seed, p):
    drift, noise, clocks, keep = [Random(f"period/{i}/{seed}") for i in range(4)]
    n = p["beats"]
    base = list(accumulate([p["nominal"]] + [p["drift"]*(2*drift.random()-1) for _ in range(n)]))[1:]
    jump = (1 - 2*drift.getrandbits(1)) * p["shock"]
    cells = []
    for mask in range(8):
        periods = [x + (jump if mask & 1 and t >= p["shock_beat"] else 0) for t,x in enumerate(base)]
        cells.append(dict(beat_period=periods, period_reports=[[] for _ in range(n-1)]))
    for t in range(n-1):
        for _ in range(3):
            wait = clocks.randrange(p["late_delay"] + 1)
            dropped = keep.random() < p["cue_loss"]
            error = noise.normalvariate(0, p["jitter"])
            for mask, c in enumerate(cells):
                delivery = t + (wait if mask & 4 else 0)
                if delivery < n-1 and not (mask & 2 and dropped):
                    c["period_reports"][delivery].append(dict(emission=t, period=c["beat_period"][t]+error))
    return dict(conditions=cells)


def score(world, decision, p):
    losses, post, bias = [], [], []
    for cell, estimates in zip(world["conditions"], decision["period_forecast"], strict=True):
        if len(estimates) + 1 != len(cell["beat_period"]):
            raise ValueError("forecast horizon mismatch")
        for target, estimate in enumerate(estimates, 1):
            diff = estimate - cell["beat_period"][target]
            losses.append(abs(diff))
            bias.append(diff)
            if 0 <= target - p["shock_beat"] < 6:
                post.append(abs(diff))
    return dict(score=fmean(losses), recovery=fmean(post or losses), bias=fmean(bias))


def diagnostics(op):
    p = op.SPEC["parameters"]
    cells = [[] for _ in range(8)]
    for seed in range(10000, 10032):
        w = generate(seed, p)
        obs = op.observe(w, p)
        arms = [op.decide(obs, p, op.SPEC[k])["period_forecast"] for k in ("baseline", "proposal")]
        if arms[0][:4] != arms[1][:4]:
            raise ArithmeticError("identical clocks must agree")
        for i, stream in enumerate(obs["conditions"]):
            mass = total = 0.
            pred = p["nominal"]
            for t, arriving in enumerate(stream):
                mass *= p["decay"]
                total *= p["decay"]
                for cue in arriving:
                    weight = p["decay"]**(t - cue["emission"])
                    mass += weight
                    total += weight * cue["period"]
                pred = (pred*p["prior_weight"] + total)/(p["prior_weight"]+mass)
                if abs(pred-arms[1][i][t]) > 1e-9:
                    raise ArithmeticError("causal recurrence mismatch")
            a,b = [score(dict(conditions=[w["conditions"][i]]),dict(period_forecast=[arm[i]]),p)
                   for arm in arms]
            cells[i].append(a["recovery"]-b["recovery"])
    return {f"gain_delayed{i>>2}_loss{(i>>1)&1}_shock{i&1}":fmean(row) for i,row in enumerate(cells)}
