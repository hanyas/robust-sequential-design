"""Compare saved policies on common objectives and audit inference on fixed paths."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax import random

from robayesed.envs.dynamics import SMCBeliefDynamics
from robayesed.envs.rewards import robust_info_gain_reward


def sibson_returns(log_normalizer: Array, log_tempered_normalizer: Array, alpha: float) -> Array:
    r"""Recover path returns from independent prior-integral estimates.

    Args:
        log_normalizer: Array
            Log integral of the path likelihood against the nominal prior.
        log_tempered_normalizer: Array
            Log integral of the alpha-powered path likelihood against that prior.
        alpha: float
            Positive evaluation alpha, different from one.

    Returns:
        Array
            Pathwise Renyi divergence from posterior to prior. The generating
            parameter must not be inserted into either integration bank.
    """
    if not math.isfinite(alpha) or alpha <= 0 or alpha == 1:
        raise ValueError("this diagnostic requires a positive alpha different from one")
    return (log_tempered_normalizer - alpha * log_normalizer) / (alpha - 1)


def objective_from_returns(returns: Array, alpha: float, *, axis: int = -1) -> Array:
    r"""Aggregate nominal-predictive path returns into the risk-sensitive objective.

    Args:
        returns: Array
            Path returns sampled under the nominal predictive distribution.
        alpha: float
            Positive evaluation alpha, different from one.
        axis: int
            Axis containing the independent trajectories.

    Returns:
        Array
            Log-mean-exp of eta times the returns, divided by eta, where
            eta = (alpha - 1) / alpha. No entropy, slew or discount is added.
    """
    if not math.isfinite(alpha) or alpha <= 0 or alpha == 1:
        raise ValueError("this diagnostic requires a positive alpha different from one")
    eta = (alpha - 1) / alpha
    returns = jnp.asarray(returns)
    return (jax.nn.logsumexp(eta * returns, axis=axis) - jnp.log(returns.shape[axis])) / eta


@partial(jax.jit, static_argnames=("alphas", "prefix_size"))
def quadrature_returns(
    quadratic: Array,
    linear: Array,
    centered_bank: Array,
    *,
    alphas: tuple[float, ...],
    prefix_size: int,
) -> tuple[Array, Array, Array]:
    r"""Numerically integrate linear-Gaussian path likelihoods over a prior bank.

    Args:
        quadratic: Array
            Quadratic path statistics, shape (N, P, P).
        linear: Array
            Linear path statistics, shape (N, P).
        centered_bank: Array
            Independent nominal-prior samples minus the reference mean, (K, P).
        alphas: tuple[float, ...]
            Evaluation alphas, all positive and different from one.
        prefix_size: int
            Smaller nested bank size used to assess integration sensitivity.

    Returns:
        tuple[Array, Array, Array]
            Full-bank and prefix-bank returns, each (N, number of alphas),
            and ordinary-posterior effective sample size for each path.
            This computes finite sample integrals, without analytical marginals.
    """
    if not 1 <= prefix_size <= centered_bank.shape[0]:
        raise ValueError("prefix_size must be between one and the full bank size")
    log_likelihood = linear @ centered_bank.T - 0.5 * jnp.einsum(
        "kp,npq,kq->nk", centered_bank, quadratic, centered_bank
    )
    full, prefix = [], []
    for power in (1.0, *alphas):
        full.append(jax.nn.logsumexp(power * log_likelihood, axis=1) - jnp.log(centered_bank.shape[0]))
        prefix.append(jax.nn.logsumexp(power * log_likelihood[:, :prefix_size], axis=1) - jnp.log(prefix_size))
    log_weights = log_likelihood - jax.nn.logsumexp(log_likelihood, axis=1, keepdims=True)
    ess = jnp.exp(-jax.nn.logsumexp(2 * log_weights, axis=1))
    returns = jnp.stack([sibson_returns(full[0], full[i + 1], a) for i, a in enumerate(alphas)], axis=1)
    lower = jnp.stack([sibson_returns(prefix[0], prefix[i + 1], a) for i, a in enumerate(alphas)], axis=1)
    return returns, lower, ess


@partial(jax.jit, static_argnames=("alphas",))
def gaussian_reference_returns(
    quadratic: Array, linear: Array, prior_covariance: Array, *, alphas: tuple[float, ...]
) -> Array:
    r"""Provide an analytical reference solely to audit numerical integration.

    Args:
        quadratic: Array
            Path statistics centered at the Gaussian prior mean, (N, P, P).
        linear: Array
            Corresponding linear path statistics, (N, P).
        prior_covariance: Array
            Positive-definite Gaussian prior covariance, (P, P).
        alphas: tuple[float, ...]
            Evaluation alphas, all positive and different from one.

    Returns:
        Array
            Reference path returns, (N, number of alphas). This reference is
            separate from the reusable numerical integration estimator.
    """
    factor = jnp.linalg.cholesky(prior_covariance)
    precision_increment = jnp.einsum("pi,npq,qj->nij", factor, quadratic, factor)
    linear = linear @ factor
    normalizers = []
    for power in (1.0, *alphas):
        precision = jnp.eye(linear.shape[-1]) + power * precision_increment
        chol = jnp.linalg.cholesky(precision)
        solved = jnp.linalg.solve(chol, (power * linear)[..., None])[..., 0]
        log_z = -jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
        normalizers.append(log_z + 0.5 * jnp.sum(solved**2, axis=-1))
    return jnp.stack([sibson_returns(normalizers[0], normalizers[i + 1], a) for i, a in enumerate(alphas)], axis=1)


def replay_ibis_returns(
    dynamics: SMCBeliefDynamics, observations: Array, designs: Array, key: Array, *, alpha: float
) -> Array:
    r"""Replay the training reward estimator on externally fixed histories.

    Args:
        dynamics: SMCBeliefDynamics
            Sibson IBIS dynamics, including the particle and kernel settings.
        observations: Array
            Fixed observations, shape (N, T + 1, observation dimension).
        designs: Array
            Fixed designs, shape (N, T, design dimension).
        key: Array
            Inference random seed, independent of trajectory generation.
        alpha: float
            Common evaluation alpha.

    Returns:
        Array
            Sum of IBIS information increments for each fixed path. This
            isolates reward-estimation error; it does not test the approximate
            predictive simulator used during training.
    """
    if dynamics.objective != "sibson":
        raise ValueError("this diagnostic only replays Sibson inference")
    count, horizon = designs.shape[:2]
    init_key, step_key = random.split(key)
    belief = jax.vmap(lambda k: dynamics.init_belief(k, alpha))(random.split(init_key, count))
    reward = robust_info_gain_reward(dynamics.likelihood, objective="sibson")

    def step(carry, time_index):
        current, total = carry
        gain = reward(
            alpha, observations[:, time_index], current, observations[:, time_index - 1], designs[:, time_index - 1]
        )
        updated, _ = dynamics.update_belief(
            random.split(random.fold_in(step_key, time_index), count),
            alpha,
            current,
            observations,
            designs,
            time_index,
        )
        return (updated, total + gain), None

    (_, returns), _ = jax.lax.scan(step, (belief, jnp.zeros(count)), jnp.arange(1, horizon + 1))
    return returns


def bootstrap_objectives(
    exponential_means: np.ndarray, alpha: float, *, num_draws: int, seed: int
) -> dict[str, np.ndarray]:
    r"""Resample training actors and common simulation banks before the logarithm.

    Args:
        exponential_means: np.ndarray
            Mean exp(eta G) per training actor and evaluation bank, shape (S, E).
        alpha: float
            Common evaluation alpha, different from one.
        num_draws: int
            Number of bootstrap replicates.
        seed: int
            Calls with the same dimensions and seed retain policy pairing.

    Returns:
        dict[str, np.ndarray]
            Joint, training-only and evaluation-only draws of the mean policy
            objective. Each policy pools simulation banks before taking its
            logarithm; different policies are averaged after the logarithm.
    """
    values = np.asarray(exponential_means, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 2 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("expected positive finite means for at least two actors and banks")
    if not math.isfinite(alpha) or alpha <= 0 or alpha == 1 or num_draws < 1:
        raise ValueError("invalid alpha or bootstrap draw count")
    rng = np.random.default_rng(seed)
    rows = rng.integers(values.shape[0], size=(num_draws, values.shape[0]))
    columns = rng.integers(values.shape[1], size=(num_draws, values.shape[1]))
    eta = (alpha - 1) / alpha
    joint, evaluation = np.empty(num_draws), np.empty(num_draws)
    for start in range(0, num_draws, 128):
        stop = min(start + 128, num_draws)
        pooled = values[:, columns[start:stop]].mean(axis=-1).T
        policy_values = np.log(pooled) / eta
        evaluation[start:stop] = policy_values.mean(axis=1)
        joint[start:stop] = np.take_along_axis(policy_values, rows[start:stop], axis=1).mean(axis=1)
    return {
        "joint": joint,
        "training": (np.log(values.mean(axis=1)) / eta)[rows].mean(axis=1),
        "evaluation": evaluation,
    }
