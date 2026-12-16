"""Edition-aware navigation. The archived v1 wire format remains independent."""

import re
from pathlib import Path
from .evidence import fingerprint
import json


def unique(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError("duplicate key " + k)
        d[k] = v
    return d


def index(rows):
    if rows["schema"] != "gnn-registry/v2":
        raise ValueError("unknown registry")
    aliases = {}
    cases = set()
    refs = set()
    for r in rows["repositories"]:
        alias = r["repository"]
        if (
            not re.fullmatch(r"gnn-[a-z0-9]+(?:-[a-z0-9]+)*", alias)
            or not re.fullmatch(r"gnn-[a-z0-9]+(?:-[a-z0-9]+)*", r["historical"])
            or not re.fullmatch(r"(?:H|B|[0-9]{2})", r["id"])
            or not re.fullmatch(r"[0-9a-f]{40}", r["baseline"])
            or not re.fullmatch(r"[a-z0-9-]+", r["case"])
            or r["case"] in cases
            or r["branch"] in refs
            or r["branch"] != "codex/" + r["case"]
            or len(r["studies"]) != len(set(r["studies"]))
            or not all(re.fullmatch("[a-z][a-z0-9_-]*", s) for s in r["studies"])
        ):
            raise ValueError("invalid study location")
        cases.add(r["case"])
        refs.add(r["branch"])
        for name in {r["id"], r["historical"], alias, r["case"]}:
            if name in aliases:
                raise ValueError("ambiguous alias")
            aliases[name] = r
    return aliases


def resolve(data, alias, study=None):
    r = index(data)[alias]
    if study is None:
        if len(r["studies"]) > 1:
            raise ValueError("specify a study")
        study = next(iter(r["studies"]), None)
    if study and study not in r["studies"]:
        raise ValueError("unknown study")
    return Path(r["repository"]) / "studies" / study if study else Path(r["repository"])


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def archive_identity(r, receipt):
    # The exact bytes are checked by the release manifest against the v1 producer.
    if (receipt["repository"], receipt["case"]) != (r["historical"], r["case"]):
        raise ValueError("historical identity mismatch")
    return r["id"]


def methods_inventory(root):
    return {
        p.relative_to(root).as_posix(): fingerprint(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }
