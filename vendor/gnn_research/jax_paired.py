"""Batched posterior inference, imported only on explicit request. JAX CPU with x64."""

import math
import os

from .paired_inference import PHASES, require


def fit(studies, prior=0.5):
    """One batch dimension per study. Never pool raw scores across studies."""
    require(type(prior) in (float, int) and math.isfinite(prior) and prior > 0, "bad prior")
    require(studies and all(set(s) == set(PHASES) for s in studies), "batch incomplete")
    for name in PHASES:
        n = len(studies[0][name])
        require(n >= 2 and all(len(s[name]) == n for s in studies), "ragged pairs")
        require(
            all(
                len(r) == 2 and all(type(x) in (float, int) and math.isfinite(x) for x in r)
                for s in studies
                for r in s[name]
            ),
            "bad endpoints",
        )
    require(len(studies[0]["stress"]) == len(studies[0]["mechanism"]), "seed length")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    require(jax.default_backend() == "cpu", "use the qualified CPU backend")

    def moments(x):
        n = x.shape[0]
        mean = jnp.mean(x, axis=0)
        center = x - mean
        # Standard Bayesian bootstrap on distinct seed labels, including repeated values.
        cov = (center.T @ center) / (n * (n + 1))
        return dict(n=jnp.array(n), mean=mean, covariance=cov, sd=jnp.sqrt(jnp.diag(cov)))

    def update(x):
        w, l, t = (jnp.sum(op(x[:, 0], 0)) for op in (jnp.greater, jnp.less, jnp.equal))
        a = jnp.stack([w + l, t]) + prior
        b = jnp.stack([w, l]) + prior
        aa, bb = a / jnp.max(a), b / jnp.max(b)
        d, q = aa[0] / aa.sum(), bb[0] / bb.sum()
        return dict(
            wins=w,
            losses=l,
            ties=t,
            moments=moments(x),
            decisive=a,
            conditional=b,
            predictive=jnp.stack([d * q, 1 - d, d * (1 - q)]),
            conditional_identified=(w + l) > 0,
        )

    @jax.jit
    @jax.vmap
    def model(data):
        return dict(
            phases={k: update(data[k]) for k in PHASES},
            shift=moments(data["stress"] - data["mechanism"]),
        )

    data = {k: jnp.asarray([s[k] for s in studies], dtype=jnp.float64) for k in PHASES}
    result = model(data)
    return [jax.tree.map(lambda x: x[i].tolist(), result) for i in range(len(studies))]
