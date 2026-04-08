from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from rsed.types import ConjugateLikelihood, GaussianBelief, GaussianPrior


def initialize_gaussian_belief(prior: GaussianPrior) -> GaussianBelief:
    return prior.to_belief()


def update_gaussian_belief(
    alpha: float,
    prior: GaussianPrior,
    likelihood: ConjugateLikelihood,
    belief: GaussianBelief,
    next_observation: Array,
    observation: Array,
    design: Array,
) -> GaussianBelief:
    """Alpha-tempered Kalman update.

    Uses the information form:
        posterior_prec = prior_prec + alpha * H.T @ R^{-1} @ H
        posterior_mean = posterior_prec^{-1} @ (prior_prec @ prior_mean
                                                + alpha * H.T @ R^{-1} @ (y - h))
    where likelihood.statistics(observation, design) returns (H, h, R).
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
