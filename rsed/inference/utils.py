from __future__ import annotations

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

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


def gaussian_log_prob(x: Array, mean: Array, step_size: float) -> Array:
    """Isotropic Gaussian log-density with standard deviation ``step_size``.

    Used for the forward/reverse proposal terms of the MALA acceptance
    ratio.

    Args:
        x: Array
            Evaluation point, shape (..., dim).
        mean: Array
            Mean, shape (..., dim).
        step_size: float
            Standard deviation shared by all dimensions.

    Returns:
        Array
            Log-density, shape (...).
    """
    dim = x.shape[-1]
    variance = step_size**2
    quadratic = jnp.sum(jnp.square(x - mean), axis=-1) / variance
    return -0.5 * (quadratic + dim * jnp.log(2.0 * jnp.pi * variance))


def normalize_log_weights(log_weights: Array) -> tuple[Array, Array]:
    """Normalise log-weights and return both log and linear forms.

    Args:
        log_weights: Array
            Unnormalised log-weights, shape (..., M).

    Returns:
        tuple[Array, Array]
            ``(log_weights, weights)`` normalised along the last axis.
    """
    log_norm = jax.nn.logsumexp(log_weights, axis=-1, keepdims=True)
    normalized = log_weights - log_norm
    return normalized, jnp.exp(normalized)


def effective_sample_size(log_weights: Array) -> Array:
    """Kish effective sample size of a set of log-weights.

    Args:
        log_weights: Array
            Unnormalised log-weights, shape (..., M).

    Returns:
        Array
            ESS in [1, M], shape (...).
    """
    weights = jnp.exp(log_weights - jax.nn.logsumexp(log_weights, axis=-1, keepdims=True))
    return 1.0 / jnp.sum(jnp.square(weights), axis=-1)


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


def systematic_resampling(rng_key: Array, weights: Array) -> Array:
    """Systematic resampling: one uniform, stratified inverse-CDF lookups.

    Args:
        rng_key: Array
            Random key.
        weights: Array
            Normalised weights, shape (M,).

    Returns:
        Array
            Ancestor indices, shape (M,).
    """
    num_particles = weights.shape[0]
    u = random.uniform(rng_key, ())
    cumsum = jnp.cumsum(weights)
    grid = (jnp.arange(num_particles, dtype=weights.dtype) + u) / num_particles
    indices = jnp.searchsorted(cumsum, grid, side="right")
    return jnp.clip(indices, 0, num_particles - 1).astype(jnp.int32)


def multinomial_resampling(rng_key: Array, weights: Array) -> Array:
    """Multinomial resampling: i.i.d. categorical draws from the weights.

    Args:
        rng_key: Array
            Random key.
        weights: Array
            Normalised weights, shape (M,).

    Returns:
        Array
            Ancestor indices, shape (M,).
    """
    num_particles = weights.shape[0]
    return random.choice(
        key=rng_key,
        a=jnp.arange(num_particles, dtype=jnp.int32),
        shape=(num_particles,),
        p=weights,
    )


def weighted_mean(values: Array, weights: Array) -> Array:
    """Weighted mean over the particle axis.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).

    Returns:
        Array
            Mean, shape (..., D).
    """
    return jnp.einsum("...m,...md->...d", weights, values)


def weighted_variance(values: Array, weights: Array) -> Array:
    """Weighted per-dimension variance over the particle axis.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).

    Returns:
        Array
            Variance, shape (..., D).
    """
    mean = weighted_mean(values, weights)
    centered = values - mean[..., None, :]
    return jnp.einsum("...m,...md->...d", weights, jnp.square(centered))


def _weighted_quantiles_1d(values: Array, weights: Array, probs: Array) -> Array:
    order = jnp.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cdf = jnp.cumsum(sorted_weights)
    cdf = cdf / jnp.maximum(cdf[-1], 1e-12)
    return jnp.interp(probs, cdf, sorted_values)


def weighted_quantiles(values: Array, weights: Array, probs: Array) -> Array:
    """Weighted per-dimension quantiles via the empirical CDF.

    Args:
        values: Array
            Particle values, shape (..., M, D).
        weights: Array
            Normalised weights, shape (..., M).
        probs: Array
            Quantile levels in [0, 1], shape (Q,).

    Returns:
        Array
            Quantiles, shape (..., D, Q).
    """
    batch_shape = values.shape[:-2]
    num_dims = values.shape[-1]

    flat_values = values.reshape((-1, values.shape[-2], num_dims))
    flat_weights = weights.reshape((-1, weights.shape[-1]))

    def per_batch(v: Array, w: Array) -> Array:
        # v: (M, P), w: (M,)  ->  (P, Q): per-dim quantiles stacked along axis 0.
        return jax.vmap(_weighted_quantiles_1d, in_axes=(1, None, None))(v, w, probs)

    flat_quants = jax.vmap(per_batch)(flat_values, flat_weights)
    return flat_quants.reshape(batch_shape + (num_dims, probs.shape[0]))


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
