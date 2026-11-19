"""Weighted-particle summary statistics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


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
    """Weighted quantiles of a single dimension, ignoring zero-weight entries."""
    # Zero-weight entries must not become interpolation endpoints. Move them to
    # the end, then repeat the last supported value across that CDF plateau.
    order = jnp.argsort(jnp.where(weights > 0.0, values, jnp.inf))
    sorted_values = values[order]
    sorted_weights = weights[order]
    last_valid = jnp.maximum(jnp.sum(sorted_weights > 0.0) - 1, 0)
    endpoint = jnp.where(jnp.any(weights > 0.0), sorted_values[last_valid], 0.0)
    sorted_values = jnp.where(sorted_weights > 0.0, sorted_values, endpoint)
    cdf = jnp.cumsum(sorted_weights)
    cdf = cdf / jnp.where(cdf[-1] > 0.0, cdf[-1], 1.0)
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


def weighted_covariance(values: Array, weights: Array) -> Array:
    """Weighted covariance over the particle axis with an ESS-unbiased divisor.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).

    Returns:
        Array
            Covariance, shape (..., D, D).
    """
    mean = weighted_mean(values, weights)
    centered = values - mean[..., None, :]
    total = jnp.sum(weights, axis=-1)
    divisor = total - jnp.sum(weights**2, axis=-1) / total
    cov = jnp.einsum("...m,...mi,...mj->...ij", weights, centered, centered)
    # With one effective particle there is no estimable spread. A zero
    # covariance lets proposal callers apply their explicit jitter floor.
    return cov / jnp.where(divisor > 0.0, divisor, 1.0)[..., None, None]


def weighted_moments(
    particles: Array,
    weights: Array,
    scale: float,
    jitter: float,
) -> tuple[Array, Array]:
    """Weighted Gaussian moment-match of a particle cloud.

    Args:
        particles: Array
            Particle cloud, shape (M, dim).
        weights: Array
            Normalised particle weights, shape (M,).
        scale: float
            Multiplier on the matched standard deviations.
        jitter: float
            Diagonal regulariser added to the covariance before the
            Cholesky factorisation.

    Returns:
        tuple[Array, Array]
            ``(mean, chol)`` of the matched Gaussian.
    """
    dim = particles.shape[-1]
    mu = weighted_mean(particles, weights)
    covar = scale**2 * weighted_covariance(particles, weights) + jitter * jnp.eye(dim)
    return mu, jnp.linalg.cholesky(covar)


def full_gaussian_log_prob(x: Array, mean: Array, chol: Array) -> Array:
    """Multivariate Gaussian log-density from a Cholesky factor.

    Args:
        x: Array
            Evaluation points, shape (..., dim).
        mean: Array
            Mean, shape (dim,).
        chol: Array
            Lower-triangular Cholesky factor of the covariance,
            shape (dim, dim).

    Returns:
        Array
            Log-density, shape (...).
    """
    dim = x.shape[-1]
    diff = x - mean
    solved = solve_triangular(chol, diff.reshape(-1, dim).T, lower=True)
    quadratic = jnp.sum(jnp.square(solved), axis=0).reshape(diff.shape[:-1])
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol)))
    return -0.5 * (quadratic + log_det + dim * jnp.log(2.0 * jnp.pi))


def gaussian_log_prob(x: Array, mean: Array, step_size: float) -> Array:
    """Isotropic Gaussian log-density with standard deviation ``step_size``.

    Args:
        x: Array
            Evaluation point, shape (..., dim).
        mean: Array
            Mean, shape (..., dim).
        step_size: float
            Standard deviation shared by all dimensions.

    Returns:
        Array
            Log-density, shape (...).
    """
    dim = x.shape[-1]
    variance = step_size**2
    quadratic = jnp.sum(jnp.square(x - mean), axis=-1) / variance
    return -0.5 * (quadratic + dim * jnp.log(2.0 * jnp.pi * variance))
