"""Finite non-negative masses. Impossible observations are explicit errors."""

from math import exp, fsum, isfinite, log


def _checked(weights):
    values = tuple(map(float, weights))
    if not values or any(not isfinite(w) or w < 0 for w in values):
        raise ValueError("finite nonnegative weights required")
    return values


def normalize(weights):
    values = _checked(weights)
    scale = max(values)
    if not scale:
        raise ValueError("zero support")
    z = fsum(w / scale for w in values)
    return tuple((w / scale) / z for w in values)


def posterior(prior, likelihood):
    pairs = tuple(zip(_checked(prior), _checked(likelihood), strict=True))
    log_mass = [log(p) + log(q) if p and q else -float("inf") for p, q in pairs]
    peak = max(log_mass)
    if not isfinite(peak):
        raise ValueError("zero support")
    return normalize(exp(m - peak) for m in log_mass)
