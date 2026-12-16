"""Use the same labelled observations for every inference backend."""

import argparse, json, math, os, subprocess
from pathlib import Path
from .experiment import (
    KEYS,
    PHASES,
    draw,
    read,
    require,
    fingerprint,
    digest,
    encode,
    load,
    predictive,
    summarize,
    shift,
)
from gnn_research import paired_inference as paired
from gnn_research.validation import seeds
from gnn_research.validation_rx import PROJECT, exact


def normalize(values):
    mass = sum(values)
    require(mass > 0, "zero likelihood")
    return [x / mass for x in values]


def smoother(case):
    """Finite forward-backward recursion. Columns index the previous state."""
    f = exact(case)
    y = case["observations"]
    t = case["transition"]
    a = case["likelihood"]
    probs = f.copy()
    beta = [1.0] * len(f[0])
    for i in reversed(range(1, len(y))):
        beta = normalize(
            [
                sum(t[j][k] * a[y[i]][j] * beta[j] for j in range(len(beta)))
                for k in range(len(beta))
            ]
        )
        probs[i - 1] = normalize([p * b for p, b in zip(f[i - 1], beta, strict=True)])
    return probs


def inputs(root, key, sample):
    folder = root / "studies" / key
    sid = read(folder / "binding.json")["id"]
    if sample == "historical":
        ident, ledger, values = paired.load(root, key)
        require(ident == sid, "study mismatch")
        return sid, ledger, {k: [x[0] for x in v] for k, v in values.items()}, []
    require(sample in ("validation", "registered"), "unknown sample")
    fresh = sample == "registered"
    if fresh:
        reg, roster = draw(root, key)
    else:
        roster = seeds(sid, read(folder / "draw.json")["salt"])
    file = root / "evidence" / (("public-" if fresh else "validation-") + key + ".json")
    data = read(file)
    require(
        data["study"] == sid
        and set(data["phases"]) == set(PHASES if fresh else PHASES[:2]),
        "study roster",
    )
    if fresh:
        require(
            data["labels"] == digest(roster) and data["protocol"] == digest(reg),
            "protocol mismatch",
        )
        for k, a, b in (
            ("shift", "stress", "mechanism"),
            ("restoration", "restored", "stress"),
        ):
            require(data[k] == shift(data["phases"], a, b), "shift mismatch")
    else:
        require(
            fingerprint(file)
            == read(root / "baseline.json")["files"]["evidence/" + file.name],
            "historical validation drift",
        )
    cases = []
    values = {}
    model = read(folder / "design.json")
    for ph in sorted(data["phases"]):
        blob = data["phases"][ph]
        require([r["seed"] for r in blob["rows"]] == roster, "wrong draw")
        if fresh:
            require(summarize(blob["rows"]) == blob["summary"], "summary")
        values[ph] = [r["gain"] for r in blob["rows"]]
        if (folder / "channel.py").is_file():
            p = (
                model["parameters"]
                | model["settings"]["stress" if ph == "restored" else ph]
            )
            if ph == "restored":
                p[reg["intervention"]["factor"]] = reg["intervention"]["restored"]
            cases += load(folder / "channel.py").filters(sid, p, ph)
    return sid, fingerprint(file), values, cases


def batch(root, key, sample, prior):
    require(prior in (0.5, 1.0), "registered priors only")
    sid, ledger, values, cases = inputs(root, key, sample)
    rows = [
        dict(
            study=sid,
            phase=ph,
            shape=prior,
            wins=sum(x > 0 for x in xs),
            ties=xs.count(0),
            losses=sum(x < 0 for x in xs),
        )
        for ph, xs in values.items()
    ]
    return dict(study=sid, sample=sample, ledger=ledger, prior=prior), dict(
        rows=rows, filters=cases
    )


def reference(data):
    fits = []
    for row in data["rows"]:
        p = predictive(row["wins"], row["losses"], row["ties"], row["shape"])
        fits.append(
            dict(
                study=row["study"],
                phase=row["phase"],
                **{k: p[k] for k in ("decisive", "conditional", "predictive")},
            )
        )
    return dict(
        results=fits,
        filters=[
            dict(
                generated_model=c["generated_model"],
                worker_posteriors=exact(c),
                smoothed_posteriors=smoother(c),
            )
            for c in data["filters"]
        ],
    )


def julia(data):
    env = dict(
        os.environ,
        JULIA_PKG_OFFLINE="true",
        JULIA_PKG_SERVER="",
        JULIA_LOAD_PATH="@:@stdlib",
        JULIA_PKG_PRECOMPILE_AUTO="0",
        JULIA_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CI="true",
        LOG_USING_RXINFER="false",
    )
    return json.loads(
        subprocess.check_output(
            [
                "julia",
                "--startup-file=no",
                "--history-file=no",
                f"--project={PROJECT}",
                str(PROJECT / "worker.jl"),
            ],
            input=encode(data),
            env=env,
            timeout=1200,
        )
    )


def jaxfit(data):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    rows = data["rows"]
    w, l, t, p = jnp.asarray(
        [[r[k] for k in ("wins", "losses", "ties", "shape")] for r in rows],
        dtype=jnp.float64,
    ).T
    a = jnp.stack([w + l + p, t + p], 1)
    b = jnp.stack([w + p, l + p], 1)
    d = a[:, 0] / a.sum(axis=1)
    q = b[:, 0] / b.sum(axis=1)
    x = jnp.stack([d * q, 1 - d, d * (1 - q)], 1)
    return dict(
        results=[
            dict(
                study=r["study"],
                phase=r["phase"],
                decisive=a[i].tolist(),
                conditional=b[i].tolist(),
                predictive=x[i].tolist(),
            )
            for i, r in enumerate(rows)
        ],
        filters=[],
        runtime={"jax": jax.__version__},
    )


def match(expected, actual):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), "keys")
        for k in expected:
            match(expected[k], actual[k])
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), "length")
        for x, y in zip(expected, actual, strict=True):
            match(x, y)
    elif isinstance(expected, float):
        require(
            type(actual) in (float, int) and abs(expected - actual) <= 1e-12,
            "numeric disagreement",
        )
    else:
        require(actual == expected, "identity mismatch")


def checked(meta, data, engine, output):
    expected = reference(data)
    if engine == "jax":
        expected["filters"] = []
    match(expected, {k: output[k] for k in expected})
    return dict(
        **meta,
        backend=engine,
        input_sha256=digest(data),
        worker=fingerprint(PROJECT / "worker.jl"),
        project=fingerprint(PROJECT / "Manifest.toml"),
        result=output,
    )


def check_stored(root, key):
    for p in (0.5, 1.0):
        meta, data = batch(root, key, "registered", p)
        receipt = read(root / "evidence" / f"rx-{key}-{p}.json")
        require(
            receipt == checked(meta, data, "rxinfer", receipt["result"]),
            "RxInfer input or result drift",
        )
    native = read(root / "evidence" / f"jax-{key}.json")
    record = read(root / "evidence" / f"public-{key}.json")
    match(
        {k: record[k] for k in ("study", "labels", "shift", "restoration")},
        {k: native[k] for k in ("study", "labels", "shift", "restoration")},
    )
    require(
        native["backend"] == "jax"
        and native["ledger"] == meta["ledger"]
        and native["pairs"] == 1024
        and native["ablation"] == 512,
        "JAX identity",
    )
    return dict(study=meta["study"], verified=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=KEYS)
    p.add_argument(
        "--sample", choices=("historical", "validation", "registered"), required=True
    )
    p.add_argument(
        "--backend", choices=("reference", "jax", "rxinfer"), default="reference"
    )
    p.add_argument("--prior", type=float, choices=(0.5, 1.0), default=0.5)
    args = p.parse_args()
    meta, data = batch(Path.cwd(), args.key, args.sample, args.prior)
    answer = dict(jax=jaxfit, rxinfer=julia, reference=reference)[args.backend](data)
    print(
        json.dumps(
            checked(meta, data, args.backend, answer), allow_nan=False, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
