"""Alpha-tilted posterior target and recovery of nominal weights from a tilted particle cloud."""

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
    """Sum the transition log-likelihoods of the first ``time_index`` steps at ``theta``.

    Args:
        likelihood: Likelihood
            Observation model with a log_prob method.
        theta: Array
            Parameter vector.
        observations: Array
            Observation trajectory, shape (T + 1, obs_dim), starting at the initial observation.
        designs: Array
            Design trajectory, shape (T, design_dim); ``designs[t]`` drives the transition out of ``observations[t]``.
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
    """Unnormalised log-density of the alpha-tilted posterior at ``theta``.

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
            Observation trajectory, shape (T + 1, obs_dim).
        designs: Array
            Design trajectory, shape (T, design_dim).
        time_index: int
            Number of transitions to include (1-indexed).
        objective: Objective
            Sibson tempers only the likelihood; Arimoto tempers prior and likelihood.

    Returns:
        tuple[Array, Array, Array]
            ``(log_target, log_lik, log_prior)``, the tilted log-target and
            its two components, so callers can cache them.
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
    """Recover nominal posterior weights from an alpha-tilted cloud.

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
