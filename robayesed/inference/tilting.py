"""The alpha-tilting machinery: the tempered posterior target and the de-tilting identity that recovers nominal quantities from a single alpha-tilted particle cloud."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from robayesed.inference.weights import normalize_log_weights
from robayesed.objectives import Objective
from robayesed.objectives import nominal_log_correction
from robayesed.objectives import tilted_log_density
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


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
    zero = jnp.zeros((), dtype=jnp.result_type(theta, observations, designs, jnp.float32))

    def step(total, index):
        # A masked likelihood can still produce NaN parameter gradients if it
        # is evaluated first. Keep the conditional inside the time scan, so
        # unused cache entries are never passed to the observation model.
        increment = jax.lax.cond(
            index < time_index,
            lambda: likelihood.log_prob(observations[index + 1], theta, observations[index], designs[index]),
            lambda: zero,
        )
        return total + increment, None

    total, _ = jax.lax.scan(step, zero, jnp.arange(num_steps))
    return total


def log_alpha_target(
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
    *,
    objective: Objective = "sibson",
) -> tuple[Array, Array, Array]:
    r"""Unnormalised log-density of the alpha-tilted posterior at ``theta``.

    Args:
        alpha: float
            Information-objective robustness parameter tempering the likelihood.
        prior: Prior
            Prior distribution over theta.
        likelihood: Likelihood
            Observation model with a log_prob method.
        theta: Array
            Parameter vector at which to evaluate.
        observations: Array
            (T+1, obs_dim) with observations[0] = x_0.
        designs: Array
            (T, design_dim) with designs[t-1] = xi_t.
        time_index: int
            Number of transitions to include (1-indexed).
        objective: Objective
            Sibson uses p * L**alpha; Arimoto uses (p * L)**alpha.

    Returns:
        tuple[Array, Array, Array]
            ``(log_target, log_lik, log_prior)`` — the tilted log-target
            and its two components, so callers can cache them.
    """
    log_prior = prior.log_prob(theta)
    log_lik = log_path_likelihood(
        likelihood=likelihood,
        theta=theta,
        observations=observations,
        designs=designs,
        time_index=time_index,
    )
    return tilted_log_density(log_prior, log_lik, alpha, objective), log_lik, log_prior


def nominal_log_weights_from_alpha(
    belief: SMCBelief,
    alpha: float,
    objective: Objective = "sibson",
) -> tuple[Array, Array]:
    r"""Recover nominal posterior weights from an alpha-tilted cloud.

    Args:
        belief: SMCBelief
            Alpha-tilted belief carrying ``log_weights`` and
            ``cumulative_loglik``.
        alpha: float
            Information-objective robustness parameter of the tilted belief.
        objective: Objective
            Must match the tilted target; Arimoto also removes prior tempering.

    Returns:
        tuple[Array, Array]
            Normalised nominal ``(log_weights, weights)``.
    """
    raw_log_weights = belief.log_weights + nominal_log_correction(
        belief.log_prior, belief.cumulative_loglik, alpha, objective
    )
    return normalize_log_weights(raw_log_weights)


def _particle_expectation(weights: Array, values: Array) -> Array:
    extra_event_dims = values.ndim - weights.ndim
    expanded_weights = weights.reshape(weights.shape + (1,) * extra_event_dims)
    return jnp.sum(expanded_weights * values, axis=weights.ndim - 1)


def alpha_expectation(belief: SMCBelief, values: Array) -> Array:
    r"""Expectation under the alpha-tilted belief, $\mathbb{E}_{b_t^\alpha}[v]$.

    Args:
        belief: SMCBelief
            Alpha-tilted belief providing the weights.
        values: Array
            Per-particle values with the particle axis aligned to the
            weights, shape (..., M, ...).

    Returns:
        Array
            Weighted expectation over the particle axis.
    """
    return _particle_expectation(belief.weights, values)


def nominal_expectation(belief: SMCBelief, values: Array, alpha: float, objective: Objective = "sibson") -> Array:
    r"""Expectation under the nominal belief, $\mathbb{E}_{b_t}[v]$.

    Args:
        belief: SMCBelief
            Alpha-tilted belief providing particles and weights.
        values: Array
            Per-particle values with the particle axis aligned to the
            weights, shape (..., M, ...).
        alpha: float
            Information-objective robustness parameter of the tilted belief.
        objective: Objective
            Must match the tilted target; Arimoto also removes prior tempering.

    Returns:
        Array
            Weighted expectation over the particle axis.
    """
    _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha, objective)
    return _particle_expectation(nominal_weights, values)
