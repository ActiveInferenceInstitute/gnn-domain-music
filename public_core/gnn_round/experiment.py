"""Public precommitted paired comparisons with an explicit one-factor intervention."""

import copy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json, math, statistics, subprocess
from gnn_research.evidence import fingerprint, encode
from gnn_research.validation import load, compare
from gnn_research.paired_inference import require, predictive
from gnn_execute import study

KEYS = ("primary", "second")
PHASES = ("mechanism", "stress", "restored")
N = 512


def read(path):
    return study.loads(path.read_bytes())


def digest(value):
    return sha256(study.encode(value)).hexdigest()


def source(root, key):
    require(key in KEYS, "unknown key")
    folder = root / "studies" / key
    plan = study.inspect_plan(root, key)
    params = plan["parameters"]
    restoration = read(folder / "intervention.json")
    factor = restoration["factor"]
    a, b = [(params | plan["settings"][name])[factor] for name in PHASES[:2]]
    require(a != b, "inert manipulation")
    design = read(folder / "design.json")
    require(
        plan["binding"]["id"] == read(root / "domain.json")["id"] + "." + key,
        "wrong study",
    )
    require(
        plan["settings"] == design["settings"] and params == design["parameters"],
        "parameter mismatch",
    )
    files = [
        folder / f
        for f in [
            "design.json",
            "intervention.json",
            "validation.py",
            "jax_policy.py",
            "binding.json",
        ]
    ]
    if (folder / "channel.py").exists():
        files.append(folder / "channel.py")
    files += [
        root / "round.lock.json",
        root / "methods.lock.json",
        root / "docs/registration.md",
        root / "run.sh",
    ]
    files += [f for f in (root / "src").rglob("*.py") if f.is_file()]
    files += [root / "scripts/generative.py"]
    return dict(
        schema="gnn-preregistration/v2",
        study=plan["binding"]["id"],
        plan=digest(plan),
        question=design["question"],
        unit=design["unit"],
        direction=design["direction"],
        baseline=design["baseline"],
        proposal=design["proposal"],
        recovery=design["recovery"],
        scenarios=list(PHASES),
        n=N,
        intervention=dict(restoration, stress=b, restored=a),
        inputs={str(p.relative_to(root)): fingerprint(p) for p in files},
    )


def labels(sid, salt):
    require(
        isinstance(salt, str) and len(salt) == 64 and len(bytes.fromhex(salt)) == 32,
        "invalid draw",
    )
    values = [
        int.from_bytes(
            sha256(f"public-v2/{sid}/{salt}/{i}".encode()).digest()[:8], "big"
        )
        for i in range(N)
    ]
    require(
        len(set(values)) == N and min(values) > 60127, "duplicate or reserved label"
    )
    return values


def registration(root, key):
    spec = source(root, key)
    path = root / "studies" / key / "protocol.json"
    require(spec == read(path), "protocol drift")
    for filename, expected in read(root / "round.lock.json")["files"].items():
        file = root / filename
        require(
            file.is_file() and not file.is_symlink() and fingerprint(file) == expected,
            filename,
        )
    return spec


def draw(root, key):
    spec = registration(root, key)
    folder = root / "studies" / key
    item = read(folder / "public-draw.json")
    require(
        item["study"] == spec["study"]
        and item["protocol"] == fingerprint(folder / "protocol.json"),
        "draw binding",
    )
    roster = labels(spec["study"], item["salt"])
    require(item["labels"] == digest(roster), "wrong label digest")
    return spec, roster


def ancestry(root, key):
    spec, roster = draw(root, key)
    item = read(root / "studies" / key / "public-draw.json")
    rev = item["commit"]
    require(len(rev) == 40 and set(rev) <= set("abcdef0123456789"), "protocol commit")

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args])

    git("merge-base", "--is-ancestor", rev, "HEAD")
    for path in [
        f"studies/{key}/protocol.json",
        *spec["inputs"],
        *read(root / "round.lock.json")["files"],
    ]:
        require(
            git("show", rev + ":" + path) == (root / path).read_bytes(),
            "published source drift " + path,
        )
    require(
        not git(
            "ls-tree",
            rev,
            "--",
            f"studies/{key}/public-draw.json",
            f"evidence/public-{key}.json",
        ),
        "premature draw",
    )
    return roster


def moments(xs):
    return [statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))]


def gain(a, b, direction):
    x = Fraction(b) - Fraction(a)
    return (x.numerator if x.denominator == 1 else float(x)) * (
        1 if direction == "max" else -1
    )


def summarize(rows):
    gains = [r["gain"] for r in rows]
    w = sum(g > 0 for g in gains)
    l = sum(g < 0 for g in gains)
    t = gains.count(0)
    require(
        w + l + t == len(rows) and len({r["seed"] for r in rows}) == len(rows),
        "invalid rows",
    )
    return dict(
        n=len(rows),
        wins=w,
        losses=l,
        ties=t,
        gain=moments(gains),
        changed=sum(r["changed"] for r in rows),
        changed_ties=sum(r["changed"] and r["gain"] == 0 for r in rows),
        recovery=moments([r["recovery"] for r in rows]),
        priors={str(x): predictive(w, l, t, x) for x in (0.5, 1.0)},
    )


def shift(phases, left, right):
    xs = phases[left]["rows"]
    ys = phases[right]["rows"]
    require([x["seed"] for x in xs] == [y["seed"] for y in ys], "pairing drift")
    return moments([a["gain"] - b["gain"] for a, b in zip(xs, ys, strict=True)])


class Model:
    """Adapter for trusted domain components. Both arms see copies of the same released observation."""

    def __init__(self, operator, alt):
        self.SPEC = operator.SPEC
        self.operator = operator
        self.generate = alt.generate
        self.observe = getattr(alt, "observe", operator.observe)
        self.rule = getattr(alt, "decide", operator.decide)
        self.evaluate = alt.score
        self.predictions = None
        self.canonical = {}

    def decide(self, obs, p, arm):
        expected = self.rule(obs, p, arm)
        self.canonical[arm] = digest(expected)
        if self.predictions is None:
            return expected
        actual = self.predictions[int(arm == self.SPEC["proposal"])]
        compare(expected, actual)
        return actual

    def score(self, hidden, action, p):
        gold = self.operator.score(
            copy.deepcopy(hidden), copy.deepcopy(action), p.copy()
        )
        result = self.evaluate(hidden, action, p)
        for k in ("score", "recovery"):
            require(
                math.isclose(result[k], gold[k], abs_tol=1e-9, rel_tol=1e-12),
                "independent score mismatch",
            )
        return {k: result[k] for k in ("score", "recovery")}


def run(root, key, backend="reference", smoke=False):
    plan, op = study.admit(root, key)
    folder = root / "studies" / key
    if smoke:
        reg = source(root, key)
        seeds = [10001, 10002, 10003, 10004]
    else:
        reg, seeds = draw(root, key)
    model = Model(op, load(folder / "validation.py"))
    require(
        all(
            op.SPEC[k] == reg[k]
            for k in ("baseline", "proposal", "direction", "unit", "recovery")
        ),
        "arm drift",
    )
    require(backend in ("reference", "jax"), "unknown policy backend")
    if backend == "jax":
        kernels = load(folder / "jax_policy.py").KERNELS
        require(len(kernels) == 1, "expected a single study kernel")
        kernel = next(iter(kernels.values()))
    phases = {}
    factor = reg["intervention"]["factor"]
    for ph in PHASES:
        phase = "stress" if ph == "restored" else ph
        patch = {factor: reg["intervention"]["restored"]} if ph == "restored" else {}
        params = plan["parameters"] | plan["settings"][phase] | patch
        rows = []
        raw = []
        for start in range(0, len(seeds), 128):
            batch = seeds[start : start + 128]
            predictions = [None] * len(batch)
            if backend == "jax":
                obs = [
                    model.observe(model.generate(s, params.copy()), params.copy())
                    for s in batch
                ]
                predictions = list(
                    zip(
                        *(
                            kernel(copy.deepcopy(obs), params.copy(), arm)
                            for arm in (False, True)
                        ),
                        strict=True,
                    )
                )
            for s, model.predictions in zip(batch, predictions, strict=True):
                rec = study.world(plan, model, phase, s, patch)
                raw.append(rec)
                a, b = [rec["arms"][reg[k]] for k in ("baseline", "proposal")]
                left, right = [
                    model.canonical[reg[k]] for k in ("baseline", "proposal")
                ]
                rows.append(
                    dict(
                        seed=s,
                        inputs=rec["inputs"],
                        actions=[left, right],
                        changed=left != right,
                        scores=[a["score"], b["score"]],
                        recoveries=[a["recovery"], b["recovery"]],
                        gain=gain(a["score"], b["score"], reg["direction"]),
                        recovery=b["recovery"] - a["recovery"],
                    )
                )
        summary = summarize(rows)
        engine = study.summary(raw, op.SPEC)
        require(
            [summary[k] for k in ("wins", "losses", "ties")]
            == [engine[k] for k in ("favorable", "adverse", "ties")],
            "orientation",
        )
        phases[ph] = dict(rows=rows, summary=summary)
    return dict(
        schema="gnn-public-pairs/v2",
        study=reg["study"],
        protocol=digest(reg),
        labels=digest(seeds),
        phases=phases,
        shift=shift(phases, "stress", "mechanism"),
        restoration=shift(phases, "restored", "stress"),
    )


def verify(root, key, backend):
    data = run(root, key, backend)
    file = root / "evidence" / f"public-{key}.json"
    expected = read(file)
    if backend == "reference":
        require(data == expected, "reference replay drift")
    else:
        for k in ("study", "labels", "protocol"):
            require(data[k] == expected[k], k)
        for ph in PHASES:
            for left, right in zip(
                expected["phases"][ph]["rows"], data["phases"][ph]["rows"], strict=True
            ):
                for k in ("seed", "inputs", "changed", "actions"):
                    require(left[k] == right[k], f"{ph} {k} {left['seed']}")
                for k in ("scores", "recoveries", "gain", "recovery"):
                    compare(left[k], right[k])
            compare(expected["phases"][ph]["summary"], data["phases"][ph]["summary"])
        for k in ("shift", "restoration"):
            compare(expected[k], data[k])
    return dict(
        study=data["study"],
        backend=backend,
        labels=data["labels"],
        ledger=fingerprint(file),
        shift=data["shift"],
        restoration=data["restoration"],
        pairs=2 * N,
        ablation=N,
    )
