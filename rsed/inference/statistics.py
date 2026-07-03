"""Weighted-particle summary statistics."""

from __future__ import annotations

import jax
from jax import Array
import jax.numpy as jnp


def weighted_mean(values: Array, weights: Array) -> Array:
    """Weighted mean over the particle axis.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).

    Returns:
        Array
            Mean, shape (..., D).
    """
    return jnp.einsum("...m,...md->...d", weights, values)


def weighted_variance(values: Array, weights: Array) -> Array:
    """Weighted per-dimension variance over the particle axis.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).

    Returns:
        Array
            Variance, shape (..., D).
    """
    mean = weighted_mean(values, weights)
    centered = values - mean[..., None, :]
    return jnp.einsum("...m,...md->...d", weights, jnp.square(centered))


def _weighted_quantiles_1d(values: Array, weights: Array, probs: Array) -> Array:
    order = jnp.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cdf = jnp.cumsum(sorted_weights)
    cdf = cdf / jnp.maximum(cdf[-1], 1e-12)
    return jnp.interp(probs, cdf, sorted_values)


def weighted_quantiles(values: Array, weights: Array, probs: Array) -> Array:
    """Weighted per-dimension quantiles via the empirical CDF.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).
        probs: Array
            Quantile levels in [0, 1], shape (Q,).

    Returns:
        Array
            Quantiles, shape (..., D, Q).
    """
    batch_shape = values.shape[:-2]
    num_dims = values.shape[-1]

    flat_values = values.reshape((-1, values.shape[-2], num_dims))
    flat_weights = weights.reshape((-1, weights.shape[-1]))

    def per_batch(v: Array, w: Array) -> Array:
        # v: (M, P), w: (M,)  ->  (P, Q): per-dim quantiles stacked along axis 0.
        return jax.vmap(_weighted_quantiles_1d, in_axes=(1, None, None))(v, w, probs)

    flat_quants = jax.vmap(per_batch)(flat_values, flat_weights)
    return flat_quants.reshape(batch_shape + (num_dims, probs.shape[0]))
