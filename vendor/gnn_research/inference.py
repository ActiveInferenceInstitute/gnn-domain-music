"""Chronological replay of delayed observations and scalar Gaussian learning."""

from math import isfinite
from .probability import normalize


def replay(prior, kernels, events, now):
    """Apply each transition then all observations released for that emission tick."""
    kernels = tuple(kernels)
    if now < 0 or now > len(kernels):
        raise ValueError("time outside horizon")
    by_time = {}
    for event in events:
        if event["available_at"] > now:
            continue
        t = event["emitted_at"]
        if not 1 <= t <= event["available_at"]:
            raise ValueError("noncausal release")
        by_time.setdefault(t, []).append(event["symbol"])
    history = [normalize(prior)]
    for t, kernel in enumerate(kernels[:now], 1):
        q = kernel.advance(history[-1])
        for symbol in by_time.get(t, ()):
            q = kernel.observe(q, symbol)
        history.append(q)
    return tuple(history)


def gaussian_update(mean, variance, observation, noise):
    if not all(map(isfinite, (mean, variance, observation, noise))) or variance <= 0 or noise <= 0:
        raise ValueError("finite means, positive variances required")
    k = 1 / (1 + noise / variance)
    return mean + k * (observation - mean), k * noise
