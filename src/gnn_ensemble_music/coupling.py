"""Three online phase filters over the same admissible observations."""

from dataclasses import dataclass, field
from enum import StrEnum
from math import exp, fsum, log, log1p

from .clock import Config
from .onset import View


class Filter(StrEnum):
    FIXED = "fixed"
    SYMMETRIC = "symmetric"
    SWITCHING = "switching"


@dataclass(frozen=True, slots=True)
class Parameters:
    period_ms: float
    period_gain: float
    phase_gain: float
    role_hazard: float
    role_timing_scale_ms: float
    leader_cue_probability: float
    follower_cue_probability: float

    @classmethod
    def from_config(cls, config: Config) -> "Parameters":
        return cls(**{name: getattr(config, name) for name in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class Forecast:
    target_beat: int
    targets_ms: dict[int, float]
    reference_weights: tuple[float, ...]
    role_probabilities: tuple[float, ...] | None
    period_ms: float
    correction_ms: float


def uniform_role(voices: int) -> tuple[float, ...]:
    return (1 / voices,) * voices


@dataclass(slots=True)
class History:
    voices: int
    period_ms: float
    own: list[float] = field(default_factory=list)
    latest: dict[int, tuple[int, float]] = field(default_factory=dict)
    role: tuple[float, ...] = ()

    def _roles(self, view: View, settings: Parameters) -> None:
        prior = self.role or uniform_role(self.voices)
        scores = [
            log((1 - settings.role_hazard) * value + settings.role_hazard / self.voices)
            for value in prior
        ]
        for event in view.heard:
            offset = (event.onset_ms - self.own[event.beat - 1]) / settings.role_timing_scale_ms
            scores[event.player] -= max(-2, min(2, offset))
            if event.cue is not None:
                p, q = settings.leader_cue_probability, settings.follower_cue_probability
                scores[event.player] += log(p) - log(q) if event.cue else log1p(-p) - log1p(-q)
        largest = max(scores)
        likelihoods = [max(1e-300, exp(score - largest)) for score in scores]
        total = fsum(likelihoods)
        self.role = tuple(value / total for value in likelihoods)

    def step(self, view: View, settings: Parameters) -> dict[Filter, Forecast]:
        if type(view) is not View or view.beat != len(self.own) + 1:
            raise ValueError("One ordered causal View is required per observer beat")
        if view.player >= self.voices or any(event.player >= self.voices for event in view.heard):
            raise ValueError("Player lies outside the configured ensemble")
        if self.own:
            interval = view.own_ms - self.own[-1]
            self.period_ms += settings.period_gain * (interval - self.period_ms)
        self.own.append(view.own_ms)
        self.latest[view.player] = (view.beat, view.own_ms)
        for event in view.heard:
            if event.player not in self.latest or event.beat > self.latest[event.player][0]:
                self.latest[event.player] = (event.beat, event.onset_ms)
        self._roles(view, settings)
        beat = view.beat + 1
        projections = {
            player: onset + (beat - previous) * self.period_ms
            for player, (previous, onset) in self.latest.items()
        }
        offsets = {}
        for mode in Filter:
            if mode == Filter.FIXED:
                fixed = 0 if 0 in projections else view.player
                weights = tuple(float(player == fixed) for player in range(self.voices))
            else:
                prior = self.role if mode == Filter.SWITCHING else (1.0,) * self.voices
                total = fsum(prior[player] for player in projections)
                weights = tuple(
                    value / total if player in projections else 0.0
                    for player, value in enumerate(prior)
                )
            # Center the arithmetic around the observer onset for translation invariance.
            center = fsum(
                weights[player] * (anchor - view.own_ms) for player, anchor in projections.items()
            )
            predictions = {}
            corrections = []
            for player in range(self.voices):
                if player == view.player:
                    continue
                anchor = projections[player] - view.own_ms if player in projections else center
                correction = settings.phase_gain * (center - anchor)
                predictions[player] = view.own_ms + (anchor + correction)
                corrections.append(abs(correction))
            offsets[mode] = Forecast(
                beat,
                predictions,
                weights,
                self.role if mode == Filter.SWITCHING else None,
                self.period_ms,
                fsum(corrections) / len(corrections),
            )
        return offsets
