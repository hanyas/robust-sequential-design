from __future__ import annotations

from typing import Callable

import jax
from jax import Array, numpy as jnp

from rsed.types import Likelihood, Prior, SMCBelief
from rsed.utils import (
    effective_sample_size,
    normalize_log_weights,
)


def initialize_smc_belief(
    rng_key: Array,
    prior: Prior,
    num_particles: int,
) -> SMCBelief:
    particles = prior.sample(rng_key, sample_shape=(num_particles,))
    log_prior = jax.vmap(prior.log_prob)(particles)
    return SMCBelief(
        particles=particles,
        log_weights=jnp.zeros(num_particles),
        weights=jnp.ones(num_particles) / num_particles,
        resampling_indices=jnp.arange(num_particles, dtype=jnp.int32),
        log_prior=log_prior,
        cumulative_loglik=jnp.zeros(num_particles),
    )


def resample_smc_belief(
    rng_key: Array,
    belief: SMCBelief,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    num_particles = belief.particles.shape[0]
    should_resample = effective_sample_size(belief.log_weights) < ess_threshold * num_particles

    def true_fn(current: SMCBelief) -> SMCBelief:
        indices = resample_fn(rng_key, current.weights)
        return current._replace(
            particles=current.particles[indices],
            log_weights=jnp.zeros(num_particles),
            weights=jnp.ones(num_particles) / num_particles,
            resampling_indices=indices,
            log_prior=current.log_prior[indices],
            cumulative_loglik=current.cumulative_loglik[indices],
        )

    def false_fn(current: SMCBelief) -> SMCBelief:
        indices = jnp.arange(num_particles, dtype=jnp.int32)
        return current._replace(resampling_indices=indices)

    return jax.lax.cond(should_resample, true_fn, false_fn, belief)


def update_smc_belief(
    alpha: float,
    likelihood: Likelihood,
    next_observation: Array,
    belief: SMCBelief,
    observation: Array,
    design: Array,
) -> SMCBelief:
    log_likelihoods = jax.vmap(
        lambda theta: likelihood.log_prob(
            next_observation=next_observation,
            theta=theta,
            observation=observation,
            design=design,
        )
    )(belief.particles)

    raw_log_weights = belief.log_weights + alpha * log_likelihoods
    log_weights, weights = normalize_log_weights(raw_log_weights)
    cumulative_loglik = belief.cumulative_loglik + log_likelihoods
    return belief._replace(
        weights=weights,
        log_weights=log_weights,
        cumulative_loglik=cumulative_loglik,
    )
