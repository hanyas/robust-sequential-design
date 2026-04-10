from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import Likelihood, Prior, PRNGKey, SMCBelief

# ---------------------------------------------------------------------------
# MCMC targets
# ---------------------------------------------------------------------------


def log_path_likelihood(
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
) -> Array:
    """Accumulate log p(x_1:t | xi_1:t, theta) up to time_index.

    Args:
        likelihood: Likelihood
            Observation model with a log_prob method.
        theta: Array
            Parameter vector.
        observations: Array
            (T+1, obs_dim) with observations[0] = x_0.
        designs: Array
            (T, design_dim) with designs[t-1] = xi_t.
        time_index: int
            Number of transitions to include (1-indexed).

    Returns:
        Array
            Scalar accumulated log-likelihood.
    """
    num_steps = designs.shape[0]

    def body(acc, args) -> tuple[Array, None]:
        t, next_obs, prev_obs, design = args

        def active_fn(_):
            return acc + likelihood.log_prob(
                next_observation=next_obs,
                theta=theta,
                observation=prev_obs,
                design=design,
            )

        next_acc = jax.lax.cond(t < time_index, active_fn, lambda _: acc, None)
        return next_acc, None

    acc_log_lik, _ = jax.lax.scan(
        f=body,
        init=jnp.array(0.0),
        xs=(
            jnp.arange(num_steps),
            observations[1:],
            observations[:-1],
            designs,
        ),
    )
    return acc_log_lik


def log_alpha_target(
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
) -> tuple[Array, Array, Array]:
    log_prior = prior.log_prob(theta)
    log_lik = log_path_likelihood(
        likelihood=likelihood,
        theta=theta,
        observations=observations,
        designs=designs,
        time_index=time_index,
    )
    return log_prior + alpha * log_lik, log_lik, log_prior


def gaussian_log_prob(x: Array, mean: Array, step_size: float) -> Array:
    dim = x.shape[-1]
    variance = step_size**2
    quadratic = jnp.sum(jnp.square(x - mean), axis=-1) / variance
    return -0.5 * (quadratic + dim * jnp.log(2.0 * jnp.pi * variance))


# ---------------------------------------------------------------------------
# SMC weights
# ---------------------------------------------------------------------------


def normalize_log_weights(log_weights: Array) -> tuple[Array, Array]:
    log_norm = jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    normalized = log_weights - log_norm
    return normalized, jnp.exp(normalized)


def effective_sample_size(log_weights: Array) -> Array:
    weights = jnp.exp(log_weights - jax.nn.logsumexp(log_weights, axis=-1, keepdims=True))
    return 1.0 / jnp.sum(jnp.square(weights), axis=-1)


def nominal_log_weights_from_alpha(
    belief: SMCBelief,
    alpha: float,
) -> tuple[Array, Array]:
    raw_log_weights = belief.log_weights + (1.0 - alpha) * belief.cumulative_loglik
    return normalize_log_weights(raw_log_weights)


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------


def systematic_resampling(rng_key: PRNGKey, weights: Array) -> Array:
    num_particles = weights.shape[0]
    u = random.uniform(rng_key, ())
    cumsum = jnp.cumsum(weights)
    grid = (jnp.arange(num_particles, dtype=weights.dtype) + u) / num_particles
    indices = jnp.searchsorted(cumsum, grid, side="right")
    return jnp.clip(indices, 0, num_particles - 1).astype(jnp.int32)


def multinomial_resampling(rng_key: PRNGKey, weights: Array) -> Array:
    num_particles = weights.shape[0]
    return random.choice(
        key=rng_key,
        a=jnp.arange(num_particles, dtype=jnp.int32),
        shape=(num_particles,),
        p=weights,
    )


# ---------------------------------------------------------------------------
# Weighted statistics
# ---------------------------------------------------------------------------


def weighted_mean(values: Array, weights: Array) -> Array:
    return jnp.einsum("...m,...md->...d", weights, values)


def weighted_variance(values: Array, weights: Array) -> Array:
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
    batch_shape = values.shape[:-2]
    num_dims = values.shape[-1]

    flat_values = values.reshape((-1, values.shape[-2], num_dims))
    flat_weights = weights.reshape((-1, weights.shape[-1]))

    def per_batch(v: Array, w: Array) -> Array:
        return jax.vmap(_weighted_quantiles_1d, in_axes=(1, None, None), out_axes=1)(v, w, probs)

    flat_quantiles = jax.vmap(per_batch)(flat_values, flat_weights)
    return flat_quantiles.reshape(batch_shape + (num_dims, probs.shape[0]))


# ---------------------------------------------------------------------------
# Particle expectations
# ---------------------------------------------------------------------------


def _particle_expectation(weights: Array, values: Array) -> Array:
    extra_event_dims = values.ndim - weights.ndim
    expanded_weights = weights.reshape(weights.shape + (1,) * extra_event_dims)
    return jnp.sum(expanded_weights * values, axis=weights.ndim - 1)


def alpha_expectation(belief: SMCBelief, values: Array) -> Array:
    return _particle_expectation(belief.weights, values)


def nominal_expectation(belief: SMCBelief, values: Array, alpha: float) -> Array:
    _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
    return _particle_expectation(nominal_weights, values)
