from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array

from rsed.types import ConjugateLikelihood, GaussianBelief, GaussianPrior, Likelihood, Prior, PRNGKey, SMCBelief
from rsed.utils import tree_take

from .utils import effective_sample_size, normalize_log_weights


def initialize_smc_belief(
    rng_key: PRNGKey,
    prior: Prior,
    num_particles: int,
) -> SMCBelief:
    """Initialize an SMC belief by sampling particles from the prior.

    Args:
        rng_key: PRNGKey
            Random key.
        prior: Prior
            Prior distribution over theta.
        num_particles: int
            Number of particles M.

    Returns:
        SMCBelief
            Initial belief with uniform weights.
    """
    particles = prior.sample(rng_key, sample_shape=(num_particles,))
    log_prior = jax.vmap(prior.log_prob)(particles)
    return SMCBelief(
        particles=particles,
        log_weights=jnp.zeros(num_particles),
        weights=jnp.ones(num_particles) / num_particles,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        log_prior=log_prior,
        cumulative_loglik=jnp.zeros(num_particles),
    )


def resample_smc_belief(
    rng_key: PRNGKey,
    belief: SMCBelief,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> SMCBelief:
    """Conditionally resample belief particles when ESS drops below threshold.

    Args:
        rng_key: PRNGKey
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
        return current._replace(
            particles=tree_take(current.particles, indices),
            log_weights=jnp.zeros(num_particles),
            weights=jnp.ones(num_particles) / num_particles,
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


def initialize_gaussian_belief(prior: GaussianPrior) -> GaussianBelief:
    """Initialize a Gaussian belief from a Gaussian prior.

    Args:
        prior: GaussianPrior
            Gaussian prior distribution.

    Returns:
        GaussianBelief
            Initial belief matching the prior moments.
    """
    return prior.to_belief()


def update_gaussian_belief(
    alpha: float,
    belief: GaussianBelief,
    likelihood: ConjugateLikelihood,
    next_observation: Array,
    observation: Array,
    design: Array,
) -> GaussianBelief:
    """Alpha-tempered Kalman update.

    Args:
        alpha: float
            Robustness parameter in (0, 1].
        belief: GaussianBelief
            Current Gaussian belief state.
        likelihood: ConjugateLikelihood
            Linear-Gaussian likelihood with sufficient statistics.
        next_observation: Array
            New observation $x_{t+1}$.
        observation: Array
            Previous observation $x_t$.
        design: Array
            Design $\\xi_t$ applied at the current step.

    Returns:
        GaussianBelief
            Updated Gaussian belief after the Kalman update.
    """
    H, h, R = likelihood.statistics(observation=observation, design=design)

    prior_prec = jnp.linalg.inv(belief.cov)
    lklhd_prec = jnp.linalg.inv(R)

    posterior_prec = prior_prec + alpha * H.T @ lklhd_prec @ H
    posterior_cov = jnp.linalg.inv(posterior_prec)

    prior_info = prior_prec @ belief.mean
    lklhd_info = alpha * H.T @ lklhd_prec @ (next_observation - h)
    posterior_mean = posterior_cov @ (prior_info + lklhd_info)

    return GaussianBelief(mean=posterior_mean, cov=posterior_cov)
