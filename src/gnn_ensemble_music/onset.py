"""Exogenous oscillator playback and finite causal observation frames."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite

from .clock import Config, address, check_order, score_clock


@dataclass(frozen=True, slots=True)
class Playback:
    pulse_ms: tuple[float, ...]
    onsets_ms: tuple[tuple[float, ...], ...]
    leader: tuple[int, ...]
    cues: tuple[tuple[bool, ...], ...]


@dataclass(frozen=True, slots=True)
class Heard:
    beat: int
    player: int
    onset_ms: float
    delivered_ms: float
    cue: bool | None


@dataclass(frozen=True, slots=True)
class View:
    beat: int
    player: int
    own_ms: float
    heard: tuple[Heard, ...]

    def __post_init__(self) -> None:
        if type(self.heard) is not tuple or any(type(event) is not Heard for event in self.heard):
            raise TypeError("View accepts only immutable Heard records")
        if type(self.beat) is not int or self.beat < 1 or not isfinite(self.own_ms):
            raise ValueError("View contains an inadmissible own event")
        if type(self.player) is not int or self.player < 0:
            raise ValueError("View contains an inadmissible observer")
        if any(
            type(event.beat) is not int
            or not 1 <= event.beat <= self.beat
            or type(event.player) is not int
            or event.player < 0
            or not isfinite(event.onset_ms)
            or not isfinite(event.delivered_ms)
            or (event.cue is not None and type(event.cue) is not bool)
            or event.delivered_ms > self.own_ms
            or event.player == self.player
            or event.delivered_ms < event.onset_ms
            for event in self.heard
        ):
            raise ValueError("View contains an inadmissible partner event")


def generate_playback(config: Config, seed: int, voices: int) -> Playback:
    clock = score_clock(config)
    phases = [0.0] * voices
    onsets = []
    cues = []
    leaders = []
    for beat, pulse in enumerate(clock, 1):
        leader = int(beat >= config.switch_beat)
        leaders.append(leader)
        signals = []
        for player in range(voices):
            target = config.leader_phase_ms if player == leader else 0.0
            impulse = (
                config.impulse_ms
                if (beat, player) == (config.impulse_beat, config.impulse_player)
                else 0.0
            )
            jitter = address(seed, "phase", player, beat).uniform(
                -config.innovation_bound_ms, config.innovation_bound_ms
            )
            phases[player] = (
                config.phase_retention * phases[player]
                + (1 - config.phase_retention) * target
                + jitter
                + impulse
            )
            probability = (
                config.leader_cue_probability
                if player == leader
                else config.follower_cue_probability
            )
            signals.append(address(seed, "cue", player, beat).random() < probability)
        onsets.append(tuple(pulse + phase for phase in phases))
        cues.append(tuple(signals))
    return Playback(clock, tuple(onsets), tuple(leaders), tuple(cues))


def observations(
    playback: Playback, voices: int, delay: float, include_cues: bool
) -> Iterator[View]:
    """Yield one local forecast opportunity per observer per beat from a causal queue."""
    check_order(playback.onsets_ms, voices)
    pending: list[Heard] = []
    consumed: list[set[tuple[int, int]]] = [set() for _ in range(voices)]
    for beat, row in enumerate(playback.onsets_ms, 1):
        if beat == len(playback.onsets_ms):
            break
        pending.extend(
            Heard(
                beat,
                player,
                onset,
                onset + delay,
                playback.cues[beat - 1][player] if include_cues else None,
            )
            for player, onset in enumerate(row)
        )
        pending.sort(key=lambda event: (event.delivered_ms, event.beat, event.player))
        for observer, instant in sorted(enumerate(row), key=lambda item: (item[1], item[0])):
            heard = tuple(
                event
                for event in pending
                if event.player != observer
                and event.delivered_ms <= instant
                and (event.beat, event.player) not in consumed[observer]
            )
            consumed[observer].update((event.beat, event.player) for event in heard)
            yield View(beat, observer, instant, heard)
        pending = [
            event
            for event in pending
            if any(
                player != event.player and (event.beat, event.player) not in seen
                for player, seen in enumerate(consumed)
            )
        ]
