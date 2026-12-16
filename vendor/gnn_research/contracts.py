"""Study contracts and reproducible allocation of simulation worlds."""

from dataclasses import dataclass
from math import isfinite


def numeric(row):
    if (
        not isinstance(row, dict)
        or not row
        or any(
            not isinstance(key, str) or type(x) not in (float, int) or not isfinite(x)
            for key, x in row.items()
        )
    ):
        raise ValueError("expected named finite scalar measurements")
    return row


@dataclass(frozen=True)
class Design:
    baseline: str
    proposal: str
    direction: str
    development: str
    heldout: str
    exhaustive: tuple = ()

    @classmethod
    def read(cls, spec):
        for key in (
            "question",
            "unit",
            "finding",
            "limitation",
            "baseline",
            "proposal",
            "direction",
            "development",
            "heldout",
        ):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError(key)
        obj = cls(
            *(spec[key] for key in ("baseline", "proposal", "direction", "development", "heldout")),
            tuple(spec.get("seeds", ())),
        )
        if (
            obj.direction not in ("min", "max")
            or obj.baseline == obj.proposal
            or obj.development == obj.heldout
            or len(set(obj.exhaustive)) != len(obj.exhaustive)
            or any(type(k) != int for k in obj.exhaustive)
        ):
            raise ValueError("ambiguous design")
        numeric(spec["parameters"])
        return obj

    def allocation(self, phase):
        if phase not in ("development", "heldout"):
            raise ValueError(phase)
        return self.exhaustive or (
            range(1000, 1064) if phase == "development" else range(50000, 50128)
        )

    def validate(self, result):
        if set(result) != {"public", "truth", "scores", "recovery"}:
            raise ValueError("world must separate public records from evaluator truth")
        if not isinstance(result["truth"], dict) or type(result["public"]) not in (
            dict,
            list,
            tuple,
        ):
            raise ValueError("malformed records")
        numeric(result["recovery"])
        if not {self.baseline, self.proposal} <= numeric(result["scores"]).keys():
            raise ValueError("missing comparison arm")
