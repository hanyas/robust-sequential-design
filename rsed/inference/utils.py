from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from rsed.types import Likelihood, Prior, SMCBelief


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
    init_obs = likelihood.init_obs
    prev_observations = jnp.vstack([init_obs, observations[:-1]])

    def body(acc: Array, xs) -> tuple[Array, None]:
        t, observation, prev_observation, design = xs

        def active_fn(_):
            return acc + likelihood.log_prob(
                next_observation=observation,
                theta=theta,
                observation=prev_observation,
                design=design,
            )

        next_acc = jax.lax.cond(t < time_index, active_fn, lambda _: acc, operand=None)
        return next_acc, None

    final_acc, _ = jax.lax.scan(
        f=body,
        init=jnp.array(0.0),
        xs=(
            jnp.arange(observations.shape[0]),
            observations,
            prev_observations,
            designs,
        ),
    )
    return final_acc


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
    loglik = log_path_likelihood(
        likelihood=likelihood,
        theta=theta,
        observations=observations,
        designs=designs,
        time_index=time_index,
    )
    return log_prior + alpha * loglik, loglik, log_prior


# ---------------------------------------------------------------------------
# SMC weights
# ---------------------------------------------------------------------------

def normalize_log_weights(log_weights: Array) -> tuple[Array, Array]:
    log_norm = jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    normalized = log_weights - log_norm
    return normalized, jnp.exp(normalized)


def effective_sample_size(log_weights: Array) -> Array:
    weights = jnp.exp(
        log_weights - jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    )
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

def systematic_resampling(rng_key: Array, weights: Array) -> Array:
    from jax import random
    num_particles = weights.shape[0]
    u0 = random.uniform(rng_key, ())
    cumsum = jnp.cumsum(weights)
    grid = (jnp.arange(num_particles, dtype=weights.dtype) + u0) / num_particles
    indices = jnp.searchsorted(cumsum, grid, side="right")
    return jnp.clip(indices, 0, num_particles - 1).astype(jnp.int32)


def multinomial_resampling(rng_key: Array, weights: Array) -> Array:
    from jax import random
    num_particles = weights.shape[0]
    return random.choice(
        rng_key,
        a=jnp.arange(num_particles, dtype=jnp.int32),
        shape=(num_particles,),
        p=weights,
    )


# ---------------------------------------------------------------------------
# Weighted statistics (particle/belief summaries)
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
        return jax.vmap(_weighted_quantiles_1d, in_axes=(1, None, None), out_axes=1)(
            v, w, probs
        )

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

