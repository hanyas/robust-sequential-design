"""
The alpha-tilting machinery: the tempered posterior target and the
de-tilting identity that recovers nominal quantities from a single
alpha-tilted particle cloud.
"""

from __future__ import annotations

import jax
from jax import Array
import jax.numpy as jnp

from rsed.inference.weights import normalize_log_weights
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief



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

    def body(acc, args) -> tuple[Array, None]:
        t, next_obs, prev_obs, design = args

        def active_fn(_):
            return acc + likelihood.log_prob(next_obs, theta, prev_obs, design)

        next_acc = jax.lax.cond(t < time_index, active_fn, lambda _: acc, None)
        return next_acc, None

    acc_log_lik, _ = jax.lax.scan(
        f=body,
        init=jnp.array(0.0),
        xs=(
            jnp.arange(num_steps),
            observations[1:],
            observations[:-1],
            designs,
        ),
    )
    return acc_log_lik


def log_alpha_target(
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
) -> tuple[Array, Array, Array]:
    r"""Unnormalised log-density of the alpha-tilted posterior at ``theta``.

    Evaluates $\log p(\theta) + \alpha\,\ell_t(\theta)$ with
    $\ell_t(\theta) = \sum_{s<t} \log f(x_{s+1} \mid x_s, \xi_s, \theta)$
    — the stationary target of the SMC rejuvenation kernels.

    Args:
        alpha: float
            Sibson robustness parameter tempering the likelihood.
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
    return log_prior + alpha * log_lik, log_lik, log_prior


def nominal_log_weights_from_alpha(
    belief: SMCBelief,
    alpha: float,
) -> tuple[Array, Array]:
    r"""Recover nominal posterior weights from an alpha-tilted cloud.

    Applies the de-tilting identity: with per-particle cumulative
    log-likelihood $\ell^{(i)}$, the same particles reweighted by
    $\bar{w}^{(i)} \propto w^{(i)} \exp\{(1 - \alpha)\,\ell^{(i)}\}$
    approximate the nominal posterior $b_t$, so no second filter under
    the unpowered likelihood is needed.

    Args:
        belief: SMCBelief
            Alpha-tilted belief carrying ``log_weights`` and
            ``cumulative_loglik``.
        alpha: float
            Sibson robustness parameter of the tilted belief.

    Returns:
        tuple[Array, Array]
            Normalised nominal ``(log_weights, weights)``.
    """
    raw_log_weights = belief.log_weights + (1.0 - alpha) * belief.cumulative_loglik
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


def nominal_expectation(belief: SMCBelief, values: Array, alpha: float) -> Array:
    r"""Expectation under the nominal belief, $\mathbb{E}_{b_t}[v]$.

    De-tilts the belief weights via
    :func:`nominal_log_weights_from_alpha` before averaging, so nominal
    and tilted expectations come from one particle cloud.

    Args:
        belief: SMCBelief
            Alpha-tilted belief providing particles and weights.
        values: Array
            Per-particle values with the particle axis aligned to the
            weights, shape (..., M, ...).
        alpha: float
            Sibson robustness parameter of the tilted belief.

    Returns:
        Array
            Weighted expectation over the particle axis.
    """
    _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
    return _particle_expectation(nominal_weights, values)
