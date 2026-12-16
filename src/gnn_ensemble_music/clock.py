"""Configuration, score clock and deterministic streams."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random

SCHEMA = "gnn-ensemble-music/config-v1"
TIME_UNIT = "ms"


@dataclass(frozen=True, slots=True)
class Config:
    schema: str
    voices: tuple[int, ...]
    beats: int
    start_ms: float
    period_ms: float
    new_period_ms: float
    switch_beat: int
    impulse_beat: int
    impulse_player: int
    impulse_ms: float
    phase_retention: float
    innovation_bound_ms: float
    leader_phase_ms: float
    delay_ms: float
    leader_cue_probability: float
    follower_cue_probability: float
    period_gain: float
    phase_gain: float
    role_hazard: float
    role_timing_scale_ms: float
    recovery_limit_ms: float
    recovery_run: int

    @property
    def digest(self) -> str:
        return sha256(json_bytes(asdict(self))).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate configuration key")
    return value


def load_config(path: Path) -> Config:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(data, dict) or set(data) != set(Config.__dataclass_fields__):
        raise ValueError("Unexpected or missing configuration fields")
    if data["schema"] != SCHEMA:
        raise ValueError("Unknown config schema")
    voices = data["voices"]
    if (
        not isinstance(voices, list)
        or not voices
        or any(type(number) is not int or not 2 <= number <= 8 for number in voices)
        or len(set(voices)) != len(voices)
    ):
        raise ValueError("voices must be a unique ordered list of ensemble sizes from 2 to 8")
    data["voices"] = tuple(voices)
    for name in ("beats", "impulse_beat", "switch_beat", "impulse_player", "recovery_run"):
        if type(data[name]) is not int:
            raise ValueError(f"{name} must be an integer")
    config = Config(**data)
    if not 2 <= config.beats <= 4096:
        raise ValueError("beats must be from 2 to 4096")
    if (
        not 1 <= config.impulse_beat <= config.beats
        or not 2 <= config.switch_beat <= config.beats
        or not 0 <= config.impulse_player < min(config.voices)
        or not 1 <= config.recovery_run <= config.beats
    ):
        raise ValueError("Invalid intervention, role change or recovery coordinate")
    for name in set(data) - {
        "schema",
        "voices",
        "beats",
        "impulse_beat",
        "switch_beat",
        "impulse_player",
        "recovery_run",
    }:
        if type(data[name]) not in (int, float) or not -1e9 <= data[name] <= 1e9:
            raise ValueError(f"{name} must be finite and within [-1e9, 1e9]")
    for name in ("period_gain", "phase_gain", "role_hazard", "phase_retention"):
        if not 0 <= data[name] < 1:
            raise ValueError(f"{name} must be in [0, 1)")
    for name in ("leader_cue_probability", "follower_cue_probability"):
        if not 0 < data[name] < 1:
            raise ValueError(f"{name} must be in (0, 1)")
    for name in ("period_ms", "new_period_ms", "role_timing_scale_ms", "recovery_limit_ms"):
        if not data[name] > 0:
            raise ValueError(f"{name} must be positive")
    if config.delay_ms < 0 or config.innovation_bound_ms < 0:
        raise ValueError("Delay and innovation bound must be nonnegative")
    return config


def address(seed: int, stream: str, player: int, beat: int) -> Random:
    data = f"{seed}/{stream}/{player}/{beat}".encode()
    return Random(int.from_bytes(sha256(data).digest()))


def score_clock(config: Config) -> tuple[float, ...]:
    values = [config.start_ms]
    for beat in range(2, config.beats + 1):
        period = config.period_ms if beat < config.switch_beat else config.new_period_ms
        values.append(values[-1] + period)
    return tuple(values)


def check_order(onsets: tuple[tuple[float, ...], ...], voices: int) -> None:
    if not onsets or any(len(row) != voices or not all(map(isfinite, row)) for row in onsets):
        raise ValueError("Playback must have a complete finite onset matrix")
    if any(max(left) >= min(right) for left, right in zip(onsets, onsets[1:], strict=False)):
        raise ValueError("Playback beats overlap and cannot support a strict next-beat forecast")
