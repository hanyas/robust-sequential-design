"""Exact information increments for conjugate Gaussian-mixture beliefs."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from robayesed.types import GaussianLikelihood


class MixtureInformationIncrements(NamedTuple):
    """Batch-major information increments and predictive log densities."""

    total: Array
    component: Array
    within_components: Array
    log_predictive: Array


def information_gain_increments(
    likelihood: GaussianLikelihood,
    observations: Array,
    designs: Array,
    *,
    log_weights: Array,
    means: Array,
    covariances: Array,
) -> MixtureInformationIncrements:
    r"""Accumulate exact posterior-to-previous-belief KL increments.

    Args:
        likelihood: GaussianLikelihood
            Likelihood linear in the unknown parameter, conditional on history
            and design. It must be the same for every mixture component.
        observations: Array
            Observations with shape (N, T + 1, observation dimension).
        designs: Array
            Designs with shape (N, T, design dimension).
        log_weights: Array
            Initial component log weights, shape (C,). They are normalized
            internally; at least one must be finite.
        means: Array
            Initial component means, shape (C, parameter dimension).
        covariances: Array
            Positive-definite component covariances, shape (C, P, P).

    Returns:
        MixtureInformationIncrements
            Four arrays of shape (N, T): total KL, component-membership KL,
            posterior-weighted within-component KL, and log predictive density.
            Averaging summed total increments over histories from this prior
            and likelihood estimates Shannon EIG. Parameter integration is
            exact; the expectation over histories remains Monte Carlo.

    Since the likelihood is component independent conditional on theta,
    p(component | theta, history) does not change after an observation.
    Consequently the joint KL for (component, theta) equals the marginal KL
    for theta, even when the Gaussian components overlap. This is why the
    component and Gaussian KL terms below are an exact decomposition.
    """
    observations, designs = jnp.asarray(observations), jnp.asarray(designs)
    log_weights, means, covariances = map(jnp.asarray, (log_weights, means, covariances))
    if observations.ndim != 3 or designs.ndim != 3:
        raise ValueError("observations and designs must be batch-major trajectories")
    count, horizon = designs.shape[:2]
    if count == 0 or horizon == 0:
        raise ValueError("at least one trajectory and transition are required")
    if observations.shape != (count, horizon + 1, likelihood.obs_dim):
        raise ValueError("observations must have shape (N, T + 1, observation dimension)")
    if designs.shape[-1] != likelihood.design_dim:
        raise ValueError("designs have the wrong trailing dimension")
    if log_weights.ndim != 1 or log_weights.size == 0:
        raise ValueError("log_weights must be a nonempty vector")
    components, dimension = log_weights.size, likelihood.param_dim
    if means.shape != (components, dimension) or covariances.shape != (components, dimension, dimension):
        raise ValueError("incompatible mixture mean or covariance shapes")

    initial = (
        jnp.broadcast_to(jax.nn.log_softmax(log_weights), (count, components)),
        jnp.broadcast_to(means, (count, components, dimension)),
        jnp.broadcast_to(covariances, (count, components, dimension, dimension)),
    )

    def step(belief, transition):
        weights, current_means, current_covariances = belief
        previous, following, design = transition
        H, h, R = jax.vmap(likelihood.statistics)(previous, design)
        predicted_means = jnp.einsum("nop,ncp->nco", H, current_means) + h[:, None]
        covariance_times_H = jnp.einsum("ncpq,noq->ncpo", current_covariances, H)
        signal_covariance = jnp.einsum("nop,ncpv->ncov", H, covariance_times_H)
        predictive_covariance = signal_covariance + R[:, None]
        predictive_chol = jnp.linalg.cholesky(predictive_covariance)
        residual = following[:, None] - predicted_means
        whitened = jnp.linalg.solve(predictive_chol, residual[..., None])[..., 0]
        logdet_predictive = 2 * jnp.log(jnp.diagonal(predictive_chol, axis1=-2, axis2=-1)).sum(axis=-1)
        component_log_predictive = -0.5 * (
            likelihood.obs_dim * jnp.log(2 * jnp.pi) + logdet_predictive + jnp.sum(whitened**2, axis=-1)
        )
        log_predictive = jax.nn.logsumexp(weights + component_log_predictive, axis=-1)
        next_weights = weights + component_log_predictive - log_predictive[:, None]
        probabilities = jnp.exp(next_weights)
        # Using the likelihood difference also handles zero-weight components.
        component_gain = jnp.sum(probabilities * (component_log_predictive - log_predictive[:, None]), axis=-1)

        solved_residual = jnp.linalg.solve(predictive_covariance, residual[..., None])[..., 0]
        solved_signal = jnp.linalg.solve(predictive_covariance, signal_covariance)
        logdet_noise = jnp.linalg.slogdet(R)[1]
        # Gaussian posterior/prior KL, expressed in observation space to avoid
        # inverses and determinants of increasingly concentrated parameter beliefs.
        gaussian_kl = 0.5 * (
            logdet_predictive
            - logdet_noise[:, None]
            - jnp.trace(solved_signal, axis1=-2, axis2=-1)
            + jnp.einsum("nco,ncov,ncv->nc", solved_residual, signal_covariance, solved_residual)
        )
        within_gain = jnp.sum(probabilities * gaussian_kl, axis=-1)

        kalman_gain = jnp.linalg.solve(predictive_covariance, jnp.swapaxes(covariance_times_H, -1, -2)).swapaxes(-1, -2)
        next_means = current_means + jnp.einsum("ncpo,nco->ncp", kalman_gain, residual)
        residual_matrix = jnp.eye(dimension) - jnp.einsum("ncpo,noq->ncpq", kalman_gain, H)
        # Joseph form retains positive covariance when information is large.
        next_covariances = residual_matrix @ current_covariances @ residual_matrix.swapaxes(-1, -2) + kalman_gain @ R[
            :, None
        ] @ kalman_gain.swapaxes(-1, -2)
        next_covariances = 0.5 * (next_covariances + next_covariances.swapaxes(-1, -2))
        values = MixtureInformationIncrements(component_gain + within_gain, component_gain, within_gain, log_predictive)
        return (next_weights, next_means, next_covariances), values

    _, increments = jax.lax.scan(
        step,
        initial,
        (
            observations[:, :-1].swapaxes(0, 1),
            observations[:, 1:].swapaxes(0, 1),
            designs.swapaxes(0, 1),
        ),
    )
    return jax.tree.map(lambda value: value.swapaxes(0, 1), increments)
