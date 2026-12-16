"""Estimate paired performance, uncertainty and losses without pooling time steps."""

from statistics import fmean, stdev
from math import log, sqrt


def describe(xs, *, exhaustive=False):
    xs = tuple(xs)
    if not xs:
        raise ValueError("empty sample")
    se = None if exhaustive or len(xs) == 1 else stdev(xs) / sqrt(len(xs))
    return dict(mean=fmean(xs), se=se, min=min(xs), max=max(xs))


def summarize(rows, design):
    rows = list(rows)

    def summary(xs):
        return describe(xs, exhaustive=bool(design.exhaustive))

    def by_arm(key):
        names = rows[0][key].keys()
        if any(x[key].keys() != names for x in rows):
            raise ValueError("world-dependent metric roster")
        return {name: summary(x[key][name] for x in rows) for name in sorted(names)}

    diff = [x["scores"][design.proposal] - x["scores"][design.baseline] for x in rows]
    sign = -1 if design.direction == "min" else 1
    return dict(
        n=len(rows),
        scores=by_arm("scores"),
        recovery=by_arm("recovery"),
        contrast={
            **summary(diff),
            "favorable": sum(sign * x > 0 for x in diff),
            "ties": sum(x == 0 for x in diff),
            "adverse": sum(sign * x < 0 for x in diff),
        },
    )


def binary_loss(p, observed):
    """Return exact logarithmic and quadratic scores, without probability clipping."""
    if not 0 <= p <= 1 or observed not in (0, 1):
        raise ValueError("binary observation required")
    q = p if observed else 1 - p
    return (-log(q) if q else float("inf"), (p - observed) ** 2)
