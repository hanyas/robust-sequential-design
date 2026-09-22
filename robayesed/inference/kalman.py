"""Conjugate linear-Gaussian beliefs: the alpha-tempered Kalman update and the closed-form nominal-posterior recovery."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from robayesed.objectives import Objective
from robayesed.objectives import prior_power
from robayesed.objectives import validate_objective
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief


def initialize_kalman_belief(prior, *, alpha: float = 1.0, objective: Objective = "sibson") -> KalmanBelief:
    """Initialize a Gaussian belief from a Gaussian prior.

    Args:
        prior:
            Gaussian prior distribution with a ``to_belief`` method.
        alpha: float
            Positive robustness parameter.
        objective: Objective
            Objective whose tilted prior is being initialized.

    Returns:
        KalmanBelief
            Prior mean and covariance for Sibson; covariance divided by
            alpha for Arimoto, the Gaussian density proportional to p**alpha.
    """
    belief = prior.to_belief()
    return belief._replace(cov=belief.cov / prior_power(alpha, objective))


def update_kalman_belief(
    alpha: float,
    belief: KalmanBelief,
    likelihood: GaussianLikelihood,
    next_observation: Array,
    observation: Array,
    design: Array,
) -> KalmanBelief:
    """Alpha-tempered Kalman update.

    Args:
        alpha: float
            Robustness parameter in (0, 1].
        belief: KalmanBelief
            Current Gaussian belief state.
        likelihood: GaussianLikelihood
            Linear-Gaussian likelihood exposing sufficient statistics via
            a ``statistics(obs, design)`` method returning ``(H, h, R)``.
        next_observation: Array
            New observation $x_{t+1}$.
        observation: Array
            Previous observation $x_t$.
        design: Array
            Design $\\xi_t$ applied at the current step.

    Returns:
        KalmanBelief
            Updated Gaussian belief after the Kalman update.
    """
    H, h, R = likelihood.statistics(observation, design)

    prior_prec = jnp.linalg.inv(belief.cov)
    lklhd_prec = jnp.linalg.inv(R)

    posterior_prec = prior_prec + alpha * H.T @ lklhd_prec @ H
    posterior_cov = jnp.linalg.inv(posterior_prec)

    prior_info = prior_prec @ belief.mean
    lklhd_info = alpha * H.T @ lklhd_prec @ (next_observation - h)
    posterior_mean = posterior_cov @ (prior_info + lklhd_info)

    return KalmanBelief(mean=posterior_mean, cov=posterior_cov)


def nominal_kalman_belief(belief: KalmanBelief, prior, alpha: float, objective: Objective = "sibson") -> KalmanBelief:
    r"""Recover the un-tilted ($\alpha=1$) Gaussian posterior from an $\alpha$-tilted one.

    Args:
        belief: KalmanBelief
            Current $\alpha$-tilted Gaussian belief.
        prior:
            Gaussian prior with ``mean`` and ``cov`` attributes.
        alpha: float
            Positive robustness parameter.
        objective: Objective
            Must match the initialization and updates of the tilted belief.

    Returns:
        KalmanBelief
            The un-tilted posterior.
    """
    if validate_objective(objective) == "arimoto":
        # Powering a Gaussian density leaves its mean unchanged and divides
        # its covariance by alpha, so nominal recovery needs no inverses.
        return belief._replace(cov=alpha * belief.cov)

    prior_prec = jnp.linalg.inv(prior.cov)
    alpha_prec = jnp.linalg.inv(belief.cov)

    nominal_prec = prior_prec + (alpha_prec - prior_prec) / alpha
    nominal_cov = jnp.linalg.inv(nominal_prec)

    prior_info = prior_prec @ prior.mean
    alpha_info = alpha_prec @ belief.mean

    nominal_info = prior_info + (alpha_info - prior_info) / alpha
    nominal_mean = nominal_cov @ nominal_info
    return KalmanBelief(mean=nominal_mean, cov=nominal_cov)
