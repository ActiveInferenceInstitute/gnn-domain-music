"""Cost-sensitive decisions for a finite prior and a menu of paid experiments."""

from math import fsum, log, isfinite
from functools import lru_cache
from .probability import normalize, posterior
from .models import channel


def branches(prior, rows):
    p = normalize(prior)
    for likelihood in zip(*channel(rows, len(p)), strict=True):
        mass = fsum(x * y for x, y in zip(p, likelihood, strict=True))
        if mass:
            yield mass, posterior(p, likelihood)


def information(prior, rows):
    """Expected KL from posterior to prior in nats, skipping impossible branches."""
    p = normalize(prior)
    return fsum(
        m * fsum(q * log(q / s) for q, s in zip(post, p) if q) for m, post in branches(p, rows)
    )


def epistemic_cost(prior, rows, fee=0.0, weight=1.0):
    """Convention G = expected acquisition cost minus weighted information gain."""
    if not all(isfinite(x) and x >= 0 for x in (fee, weight)):
        raise ValueError("invalid price or weight")
    return fee - weight * information(prior, rows)


def plan(prior, losses, experiments, horizon):
    """Minimize expected terminal loss plus fees. Use each experiment at most once."""
    p = normalize(prior)
    losses = tuple(tuple(row) for row in losses)
    if (
        type(horizon) != int
        or horizon < 0
        or not losses
        or any(len(row) != len(p) or not all(map(isfinite, row)) for row in losses)
    ):
        raise ValueError("invalid terminal decision")
    menu = {}
    for name, (cost, rows) in experiments.items():
        if name == "stop" or cost < 0 or not isfinite(cost):
            raise ValueError("invalid acquisition")
        menu[name] = (cost, channel(rows, len(p)))

    @lru_cache(None)
    def solve(q, available, depth):
        risk = min(fsum(x * y for x, y in zip(q, row)) for row in losses)
        best = risk, "stop"
        if depth:
            for action in available:
                fee, rows = menu[action]
                rest = tuple(name for name in available if name != action)
                value = fee + fsum(
                    m * solve(post, rest, depth - 1)[0] for m, post in branches(q, rows)
                )
                if value < best[0]:
                    best = value, action
        return best

    return solve(p, tuple(sorted(menu)), horizon)
