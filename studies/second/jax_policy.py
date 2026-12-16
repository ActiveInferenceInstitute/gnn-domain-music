"""Pure, batched JAX policies. Kernels consume only observations and disclosed parameters."""

from itertools import product

import jax

import jax.numpy as jnp

from jax import lax

jax.config.update("jax_enable_x64", True)

def as_float(x):
    return jnp.asarray(x, dtype=jnp.float64)

def batched(fn, *inputs):
    """Map observations over the seed axis, holding policy settings fixed."""
    values = jax.jit(jax.vmap(fn))(*inputs)
    return jax.device_get(values).tolist()

def music(rows, p, proposed):
    x = jnp.asarray(
        [[[i in pitches for i in range(12)] for pitches in o["pitch_classes"]] for o in rows],
        dtype=bool,
    )
    memory = p["retention"] if proposed else 1.0
    relative = (jnp.arange(12)[None, :] - jnp.arange(12)[:, None]) % 12
    tonic = jnp.isin(relative, jnp.array([0, 4, 7]))
    weights = jnp.where(jnp.isin(relative, jnp.array([0, 2, 4, 5, 7, 9, 11])), 1, -2)

    def policy(bars):
        def step(state, heard):
            evidence, previous = state
            fit = jnp.sum(heard * weights, axis=1)
            bonus = 2 * jnp.all(tonic == heard, axis=1)
            evidence = memory * evidence + fit + bonus
            best = jnp.where(evidence[previous] == jnp.max(evidence), previous, jnp.argmax(evidence))
            return (evidence, best), best

        return lax.scan(step, (jnp.zeros(12), jnp.int64(0)), bars)[1]

    return [{"key_estimate": v} for v in batched(policy, x)]

KERNELS = {"music": music}
