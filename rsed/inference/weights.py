"""Generic importance-weight algebra and resampling routines."""

from __future__ import annotations

import jax
from jax import Array
from jax import random
import jax.numpy as jnp


def normalize_log_weights(log_weights: Array) -> tuple[Array, Array]:
    """Normalise log-weights and return both log and linear forms.

    Args:
        log_weights: Array
            Unnormalised log-weights, shape (..., M).

    Returns:
        tuple[Array, Array]
            ``(log_weights, weights)`` normalised along the last axis.
    """
    log_norm = jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    normalized = log_weights - log_norm
    return normalized, jnp.exp(normalized)


def effective_sample_size(log_weights: Array) -> Array:
    """Kish effective sample size of a set of log-weights.

    Args:
        log_weights: Array
            Unnormalised log-weights, shape (..., M).

    Returns:
        Array
            ESS in [1, M], shape (...).
    """
    weights = jnp.exp(
        log_weights - jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    )
    return 1.0 / jnp.sum(jnp.square(weights), axis=-1)


def systematic_resampling(rng_key: Array, weights: Array) -> Array:
    """Systematic resampling: one uniform, stratified inverse-CDF lookups.

    Args:
        rng_key: Array
            Random key.
        weights: Array
            Normalised weights, shape (M,).

    Returns:
        Array
            Ancestor indices, shape (M,).
    """
    num_particles = weights.shape[0]
    u = random.uniform(rng_key, ())
    cumsum = jnp.cumsum(weights)
    grid = (jnp.arange(num_particles, dtype=weights.dtype) + u) / num_particles
    indices = jnp.searchsorted(cumsum, grid, side="right")
    return jnp.clip(indices, 0, num_particles - 1).astype(jnp.int32)


def multinomial_resampling(rng_key: Array, weights: Array) -> Array:
    """Multinomial resampling: i.i.d. categorical draws from the weights.

    Args:
        rng_key: Array
            Random key.
        weights: Array
            Normalised weights, shape (M,).

    Returns:
        Array
            Ancestor indices, shape (M,).
    """
    num_particles = weights.shape[0]
    return random.choice(
        key=rng_key,
        a=jnp.arange(num_particles, dtype=jnp.int32),
        shape=(num_particles,),
        p=weights,
    )
