"""Finite controlled hidden state models with row-stochastic kernels."""

from dataclasses import dataclass
from math import fsum, isclose
from .probability import normalize, posterior


def channel(rows, n):
    matrix = tuple(tuple(row) for row in rows)
    if len(matrix) != n or len({len(row) for row in matrix}) != 1:
        raise ValueError("kernel shape")
    for row in matrix:
        normalize(row)
        if not isclose(fsum(row), 1, abs_tol=1e-12, rel_tol=0):
            raise ValueError("kernel row sum")
    return matrix


@dataclass(frozen=True)
class Kernel:
    transition: tuple
    emission: tuple

    def __post_init__(self):
        n = len(self.transition)
        t = channel(self.transition, n)
        if len(t[0]) != n:
            raise ValueError("square transition required")
        object.__setattr__(self, "transition", t)
        object.__setattr__(self, "emission", channel(self.emission, n))

    def advance(self, prior):
        return tuple(
            fsum(w * p for w, p in zip(normalize(prior), col, strict=True))
            for col in zip(*self.transition, strict=True)
        )

    def observe(self, predicted, symbol):
        if symbol is None:
            return normalize(predicted)
        if type(symbol) != int or not 0 <= symbol < len(self.emission[0]):
            raise ValueError("observation outside alphabet")
        return posterior(predicted, (row[symbol] for row in self.emission))
