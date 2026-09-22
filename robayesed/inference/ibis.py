"""Sequential importance sampling (IBIS) updates for particle beliefs under the alpha-tempered likelihood."""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array

from robayesed.inference.weights import effective_sample_size
from robayesed.inference.weights import normalize_log_weights
from robayesed.objectives import Objective
from robayesed.objectives import prior_power
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief
from robayesed.utils import tree_take


def initialize_smc_belief(
    rng_key: Array,
    prior: Prior,
    num_particles: int,
    *,
    alpha: float = 1.0,
    objective: Objective = "sibson",
) -> SMCBelief:
    """Initialize an SMC belief by sampling particles from the prior.

    Args:
        rng_key: Array
            Random key.
        prior: Prior
            Prior distribution over theta.
        num_particles: int
            Number of particles M.
        alpha: float
            Positive robustness parameter for the initial tilted prior.
        objective: Objective
            Sibson leaves the prior unchanged; Arimoto tempers it by alpha.

    Returns:
        SMCBelief
            Particles sampled from the ordinary prior, with uniform weights
            for Sibson or prior**(alpha - 1) importance weights for Arimoto.
    """
    particles = prior.sample(rng_key, sample_shape=(num_particles,))
    log_prior = jax.vmap(prior.log_prob)(particles)

    ancestors = jnp.arange(num_particles, dtype=jnp.int32)
    # The proposal is always the ordinary prior. Arimoto targets p(theta)^alpha
    # already at time zero, so account for the proposal density here.
    power = prior_power(alpha, objective)
    log_weights, weights = normalize_log_weights((power - 1.0) * log_prior)
    cumulative_loglik = jnp.zeros(num_particles)
    return SMCBelief(
        particles=particles,
        log_weights=log_weights,
        weights=weights,
        ancestors=ancestors,
        log_prior=log_prior,
        cumulative_loglik=cumulative_loglik,
    )


def resample_smc_belief(
    rng_key: Array,
    belief: SMCBelief,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    """Conditionally resample belief particles when ESS drops below threshold.

    Args:
        rng_key: Array
            Random key.
        belief: SMCBelief
            Current belief particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS fraction to trigger resampling.

    Returns:
        SMCBelief
            Resampled belief with uniform weights, or unchanged belief.
    """
    num_particles = belief.particles.shape[0]
    should_resample = effective_sample_size(belief.log_weights) < ess_threshold * num_particles

    def do_resample(current: SMCBelief) -> SMCBelief:
        indices = resample_fn(rng_key, current.weights)
        weights = jnp.ones(num_particles) / num_particles
        log_weights = jnp.log(weights)
        return current._replace(
            particles=tree_take(current.particles, indices),
            log_weights=log_weights,
            weights=weights,
            ancestors=indices,
            log_prior=current.log_prior[indices],
            cumulative_loglik=current.cumulative_loglik[indices],
        )

    def no_resample(current: SMCBelief) -> SMCBelief:
        indices = jnp.arange(num_particles, dtype=jnp.int32)
        return current._replace(ancestors=indices)

    return jax.lax.cond(should_resample, do_resample, no_resample, belief)


def update_smc_belief(
    alpha: float,
    likelihood: Likelihood,
    next_observation: Array,
    belief: SMCBelief,
    observation: Array,
    design: Array,
) -> SMCBelief:
    """Reweight belief particles using a new observation.

    Args:
        alpha: float
            Robustness parameter in (0, 1].
        likelihood: Likelihood
            Observation model.
        next_observation: Array
            New observation $x_{t+1}$.
        belief: SMCBelief
            Current belief before incorporating the new observation.
        observation: Array
            Previous observation $x_t$.
        design: Array
            Design $\\xi_t$ applied at the current step.

    Returns:
        SMCBelief
            Updated belief with reweighted particles.
    """
    _log_prob_fn = lambda theta: likelihood.log_prob(next_observation, theta, observation, design)
    log_likelihoods = jax.vmap(_log_prob_fn)(belief.particles)

    raw_log_weights = belief.log_weights + alpha * log_likelihoods
    log_weights, weights = normalize_log_weights(raw_log_weights)
    cumulative_loglik = belief.cumulative_loglik + log_likelihoods
    return belief._replace(
        weights=weights,
        log_weights=log_weights,
        cumulative_loglik=cumulative_loglik,
    )
