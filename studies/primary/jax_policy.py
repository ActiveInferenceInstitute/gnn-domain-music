"""Primary-study decision policies. Only the GNN observation branch reaches these kernels."""

from itertools import product

import jax

from jax import lax

import jax.numpy as jnp

import numpy as np

jax.config.update("jax_enable_x64", True)

def _batch(fn, *values):
    arrays = jax.jit(jax.vmap(fn))(*(jnp.asarray(v) for v in values))
    return jax.tree.map(lambda v: np.asarray(v).tolist(), arrays)

def music(rows, p, proposed):
    # Inputs are flattened in arrival order. A report's availability is
    # gated by its delivery beat even when the weight uses emission time.
    beats = p["beats"] - 1
    shape = (len(rows), len(rows[0]["conditions"]), 3 * beats)
    arrival = np.full(shape, beats, dtype=int)
    stamp = np.full(shape, beats, dtype=int)
    period = np.zeros(shape)
    for i, obs in enumerate(rows):
        for k, stream in enumerate(obs["conditions"]):
            j = 0
            for t, reports in enumerate(stream):
                for report in reports:
                    arrival[i, k, j] = t
                    stamp[i, k, j] = report["emission"] if proposed else t
                    period[i, k, j] = report["period"]
                    j += 1
    decay = jnp.asarray([p["decay"] ** t for t in range(beats)])
    w0 = p["prior_weight"]

    def tempo(at, reported, x):
        def advance(previous, beat):
            weights = jnp.where(at <= beat, decay[jnp.maximum(beat - reported, 0)], 0.0)
            products = lax.optimization_barrier(weights * x)
            # Track the residual of each rounded addition as in compensated
            # floating-point summation. This also protects the small gain contrast.
            def accumulate(carry, v):
                total, error = carry
                rounded = lax.optimization_barrier(total + v)
                residual = jnp.where(jnp.abs(total) >= jnp.abs(v),
                    (total - rounded) + v, (v - rounded) + total)
                return (rounded, error + residual), None
            (total, error), _ = lax.scan(accumulate,
                (jnp.zeros(2), jnp.zeros(2)), jnp.stack([products, weights], 1))
            sums = total + error
            forecast = (lax.optimization_barrier(w0 * previous) + sums[0]) / (w0 + sums[1])
            return forecast, forecast

        return lax.scan(advance, float(p["nominal"]), jnp.arange(beats))[1]

    forecasts = _batch(jax.vmap(tempo), arrival, stamp, period)
    return [{"period_forecast": x} for x in forecasts]

KERNELS = {"music": music}
