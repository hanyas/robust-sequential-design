"""
Conjugate linear-Gaussian beliefs: the alpha-tempered Kalman update and
the closed-form nominal-posterior recovery.
"""

from __future__ import annotations

from jax import Array
import jax.numpy as jnp

from rsed.types import GaussianLikelihood
from rsed.types import KalmanBelief


def initialize_kalman_belief(prior) -> KalmanBelief:
    """Initialize a Gaussian belief from a Gaussian prior.

    Args:
        prior:
            Gaussian prior distribution with a ``to_belief`` method.

    Returns:
        KalmanBelief
            Initial belief matching the prior moments.
    """
    return prior.to_belief()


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


def nominal_kalman_belief(belief: KalmanBelief, prior, alpha: float) -> KalmanBelief:
    r"""Recover the un-tilted ($\alpha=1$) Gaussian posterior from an
    $\alpha$-tilted one.

    For a Gaussian prior $\mathcal{N}(\mu_0, \Sigma_0)$ and a linear-Gaussian
    likelihood, the $\alpha$-tilted and nominal posterior natural parameters
    are linear in the cumulative likelihood sufficient statistics, so the
    nominal can be reconstructed from
    $(\mu_0, \Sigma_0, \mu_\alpha, \Sigma_\alpha, \alpha)$ alone.

    Args:
        belief: KalmanBelief
            Current $\alpha$-tilted Gaussian belief.
        prior:
            Gaussian prior with ``mean`` and ``cov`` attributes.
        alpha: float
            Robustness parameter; must be non-zero.

    Returns:
        KalmanBelief
            The un-tilted posterior.
    """
    prior_prec = jnp.linalg.inv(prior.cov)
    alpha_prec = jnp.linalg.inv(belief.cov)

    nominal_prec = prior_prec + (alpha_prec - prior_prec) / alpha
    nominal_cov = jnp.linalg.inv(nominal_prec)

    prior_info = prior_prec @ prior.mean
    alpha_info = alpha_prec @ belief.mean

    nominal_info = prior_info + (alpha_info - prior_info) / alpha
    nominal_mean = nominal_cov @ nominal_info
    return KalmanBelief(mean=nominal_mean, cov=nominal_cov)
