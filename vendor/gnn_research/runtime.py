"""Addressed exogenous draws and explicit information clocks."""

import hashlib
import json
import random
from pathlib import Path


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def rng(seed, *labels):
    """Return an independent stream at a stable, policy-independent address."""
    return random.Random(int(digest([seed, *labels]), 16))


def released(records, now):
    """Preserve order, including simultaneous observations. No early delivery."""
    return tuple(row for row in records if row["available_at"] <= now)


def project_root():
    return Path(__file__).resolve().parents[2]
