"""Check the small model's procedural axes and runtime bindings offline."""

import json
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .clock import TIME_UNIT, Config, load_config, score_clock
from .coupling import Filter, Forecast, History, uniform_role
from .onset import Playback, generate_playback, observations
from .simulation import timing

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/ensemble-timing.gnn.md"
FIXTURE = ROOT / "fixtures/small.json"


def _name(symbol: object) -> str:
    if hasattr(symbol, "__qualname__"):
        return symbol.__qualname__
    return f"{symbol.__objclass__.__name__}.{symbol.__name__}"


def check_model(path: Path = MODEL) -> str:
    raw = path.read_bytes()
    sections = re.split(r"^## (.+)$", raw.decode(), flags=re.MULTILINE)
    names = sections[1::2]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate model section")
    actual = {
        name: value.strip().splitlines() for name, value in zip(names, sections[2::2], strict=True)
    }
    config = load_config(FIXTURE)
    beats, players = config.beats, max(config.voices)
    factors = {
        "pulse": (score_clock, (beats,), "float"),
        "leader": (generate_playback, (beats,), "int"),
        "phase": (generate_playback, (beats, players), "float"),
        "onset": (Playback.onsets_ms, (beats, players), "float"),
        "cue": (Playback.cues, (beats, players), "int"),
        "delivery": (observations, (beats, players), "float"),
        "local_period": (Forecast.period_ms, (beats - 1, players), "float"),
        "role": (History._roles, (beats - 1, players, players), "float"),
        "prediction": (History.step, (beats - 1, players, players), "float"),
        "cost": (Forecast.correction_ms, (beats - 1, players), "float"),
        "recovery": (timing, (1,), "int"),
    }
    expected = {
        "FactorBindings": [f"{key}={_name(value[0])}" for key, value in factors.items()],
        "StateSpaceBlock": [
            f"{name}[{','.join(map(str, shape))},type={dtype}]"
            for name, (_, shape, dtype) in factors.items()
        ],
        "AxisBindings": [
            f"beat={beats}:{_name(Config.beats)}",
            f"forecast={beats - 1}:{_name(Config.beats)}-1",
            f"player={players}:{_name(Config.voices)}",
            f"policy={len(Filter)}:{_name(Filter)}",
        ],
        "Time": [
            "DiscreteScore",
            "ContinuousOnsets",
            f"ModelTimeHorizon={beats}",
            f"TimeUnit={TIME_UNIT}",
        ],
        "ActionSpace": list(Filter),
        "PriorBindings": [
            f"role_prior={_name(uniform_role)}",
            f"period_ms={_name(Config.period_ms)}",
        ],
        "Connections": [
            "pulse>onset",
            "leader>phase",
            "leader>cue",
            "phase>onset",
            "onset>delivery",
            "delivery>local_period",
            "delivery>role",
            "cue>role",
            "local_period>prediction",
            "role>prediction",
            "prediction>cost",
            "onset>recovery",
        ],
    }
    for section, required in expected.items():
        if actual.get(section) != required:
            raise ValueError(f"Model drift in {section}")
    parameters = asdict(config)
    del parameters["schema"], parameters["beats"]
    parameters["ensemble_sizes"] = list(parameters.pop("voices"))
    pairs = [line.split("=", 1) for line in actual["InitialParameterization"]]
    recorded = dict(pairs)
    if recorded.pop("role_prior") != "uniform" or len(recorded) + 1 != len(pairs):
        raise ValueError("Model drift in role prior")
    if {key: json.loads(value) for key, value in recorded.items()} != parameters:
        raise ValueError("Model drift in InitialParameterization")
    return sha256(raw).hexdigest()
