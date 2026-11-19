"""Model-independent evaluation utilities for sequential experimental design."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.policy.pooling import UniformPoolingPolicy
from robayesed.policy.types import PoolingPolicy
from robayesed.types import Likelihood
from robayesed.types import Prior


class Trajectories(NamedTuple):
    """Parameters and batch-major trajectories used for policy evaluation.

    Attributes:
        parameters: Array
            Generating parameter of each trajectory, shape (N, param_dim).
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
    """

    parameters: Array
    observations: Array
    designs: Array


def simulate_trajectories(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: PoolingPolicy | UniformPoolingPolicy,
    *,
    num_trajectories: int,
    num_time_steps: int,
    stochastic: bool,
) -> Trajectories:
    """Generate parameters and pooling-policy-controlled trajectories.

    Args:
        rng_key: Array
            Random key.
        prior: Prior
            Prior the generating parameters are drawn from.
        likelihood: Likelihood
            Observation model.
        policy: PoolingPolicy | UniformPoolingPolicy
            Policy choosing each design from the history so far.
        num_trajectories: int
            Number of trajectories N.
        num_time_steps: int
            Horizon T.
        stochastic: bool
            Sample designs from the policy if True, otherwise use its mean.

    Returns:
        Trajectories
            Generating parameters with their observation and design paths.
    """
    rng_key = random.key_data(keys=rng_key)
    parameter_key, initial_key, rollout_key = random.split(key=rng_key, num=3)
    parameters = prior.sample(
        rng_key=parameter_key,
        sample_shape=(num_trajectories,),
    )
    initial_observations = jax.vmap(fun=likelihood.init)(random.split(key=initial_key, num=num_trajectories))

    designs = jnp.zeros(shape=(num_trajectories, num_time_steps, likelihood.design_dim))
    observations = jnp.zeros(shape=(num_trajectories, num_time_steps + 1, likelihood.obs_dim))
    observations = observations.at[:, 0].set(initial_observations)

    def step(carry, time_index):
        observation_cache, design_cache, key = carry
        key, design_key, observation_key = random.split(key=key, num=3)
        mask = (jnp.arange(num_time_steps) < time_index).astype(design_cache.dtype)
        if stochastic:
            _, design, _ = policy.sample(
                rng_key=design_key,
                observations=observation_cache,
                designs=design_cache,
                mask=mask,
            )
        else:
            _, design = policy.mean(
                observations=observation_cache,
                designs=design_cache,
                mask=mask,
            )
        next_observation = jax.vmap(fun=likelihood.sample)(
            random.split(key=observation_key, num=num_trajectories),
            parameters,
            observation_cache[:, time_index],
            design,
        )
        return (
            observation_cache.at[:, time_index + 1].set(next_observation),
            design_cache.at[:, time_index].set(design),
            key,
        ), None

    (observations, designs, _), _ = jax.lax.scan(
        f=step,
        init=(observations, designs, rollout_key),
        xs=jnp.arange(num_time_steps),
    )
    return Trajectories(
        parameters=parameters,
        observations=observations,
        designs=designs,
    )


def path_log_likelihoods(
    likelihood: Likelihood,
    observations: Array,
    designs: Array,
    parameters: Array,
) -> Array:
    """Evaluate every parameter sample against its associated trajectory.

    Args:
        likelihood: Likelihood
            Observation model.
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        parameters: Array
            Parameter samples per trajectory, shape (N, K, param_dim).

    Returns:
        Array
            Path log-likelihoods, shape (N, K).
    """
    num_trajectories, num_parameter_samples = parameters.shape[:2]

    def evaluate_trajectory(next_observation, trajectory_parameters, observation, design):
        return jax.vmap(
            fun=likelihood.log_prob,
            in_axes=(None, 0, None, None),
        )(
            next_observation,
            trajectory_parameters,
            observation,
            design,
        )

    def accumulate(log_likelihoods, trajectory_step):
        next_observations, current_observations, current_designs = trajectory_step
        step_log_likelihoods = jax.vmap(fun=evaluate_trajectory)(
            next_observations,
            parameters,
            current_observations,
            current_designs,
        )
        return log_likelihoods + step_log_likelihoods, None

    log_likelihoods, _ = jax.lax.scan(
        f=accumulate,
        init=jnp.zeros(shape=(num_trajectories, num_parameter_samples)),
        xs=(
            jnp.swapaxes(a=observations[:, 1:], axis1=0, axis2=1),
            jnp.swapaxes(a=observations[:, :-1], axis1=0, axis2=1),
            jnp.swapaxes(a=designs, axis1=0, axis2=1),
        ),
    )
    return log_likelihoods


def spce_from_log_likelihoods(log_likelihoods: Array) -> Array:
    """Return one corrected sPCE value per row of path log likelihoods.

    Args:
        log_likelihoods: Array
            Path log-likelihoods, shape (N, K); the first column belongs to the generating
            parameter and the rest to contrast parameters.

    Returns:
        Array
            Pointwise sPCE values, shape (N,).
    """
    log_likelihoods = jnp.asarray(log_likelihoods)
    if log_likelihoods.ndim != 2:
        raise ValueError("log_likelihoods must have shape (N, K)")
    if log_likelihoods.shape[0] == 0:
        raise ValueError("at least one trajectory is required")
    if log_likelihoods.shape[1] == 0:
        raise ValueError("at least one parameter sample is required")
    num_parameter_samples = log_likelihoods.shape[1]
    log_normalizer = jax.nn.logsumexp(log_likelihoods, axis=1) - jnp.log(float(num_parameter_samples))
    return log_likelihoods[:, 0] - log_normalizer


def estimate_pointwise_spce(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: PoolingPolicy,
    *,
    num_trajectories: int,
    num_parameter_samples: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> Array:
    """Estimate the pointwise sPCE integrand for every sampled trajectory.

    Args:
        rng_key: Array
            Random key.
        prior: Prior
            Prior for the generating and contrast parameters.
        likelihood: Likelihood
            Observation model.
        policy: PoolingPolicy
            Policy under evaluation.
        num_trajectories: int
            Number of simulated trajectories N.
        num_parameter_samples: int
            Number of sPCE terms K, including the generating parameter.
        num_time_steps: int
            Horizon T.
        stochastic: bool
            Sample designs from the policy if True, otherwise use its mean.

    Returns:
        Array
            Pointwise sPCE values, shape (N,); their mean estimates the policy's sPCE.
    """
    if num_parameter_samples < 1:
        raise ValueError("num_parameter_samples must be positive")

    contrast_key, rollout_key = random.split(key=rng_key, num=2)
    trajectories = simulate_trajectories(
        rng_key=rollout_key,
        likelihood=likelihood,
        prior=prior,
        policy=policy,
        num_trajectories=num_trajectories,
        num_time_steps=num_time_steps,
        stochastic=stochastic,
    )
    contrast_parameters = prior.sample(
        rng_key=contrast_key,
        sample_shape=(num_trajectories, num_parameter_samples - 1),
    )
    candidate_parameters = jnp.concatenate(
        arrays=[trajectories.parameters[:, None], contrast_parameters],
        axis=1,
    )
    log_likelihoods = path_log_likelihoods(
        likelihood=likelihood,
        observations=trajectories.observations,
        designs=trajectories.designs,
        parameters=candidate_parameters,
    )
    return spce_from_log_likelihoods(log_likelihoods)


def estimate_pointwise_spce_from_trajectories(
    likelihood: Likelihood,
    true_parameters: Array,
    observations: Array,
    designs: Array,
    contrast_parameters: Array,
    *,
    trajectory_batch_size: int = 64,
    parameter_batch_size: int = 256,
) -> Array:
    """Estimate pointwise sPCE for fixed paths using shared contrasts.

    Args:
        likelihood: Likelihood
            Observation model.
        true_parameters: Array
            Generating parameters, shape (N, P).
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        contrast_parameters: Array
            Shared contrast bank, shape (K - 1, P); each generating parameter supplies the K-th term.
        trajectory_batch_size: int
            Trajectories per evaluation batch.
        parameter_batch_size: int
            Contrast parameters per accumulation batch.

    Returns:
        Array
            Pointwise sPCE values, shape (N,).
    """
    true_parameters = jnp.asarray(true_parameters)
    observations = jnp.asarray(observations)
    designs = jnp.asarray(designs)
    contrast_parameters = jnp.asarray(contrast_parameters)
    if true_parameters.ndim != 2:
        raise ValueError("true_parameters must have shape (N, P)")
    if observations.ndim != 3 or designs.ndim != 3:
        raise ValueError("observations and designs must be batched paths")
    if observations.shape[0] != true_parameters.shape[0] or designs.shape[0] != true_parameters.shape[0]:
        raise ValueError("parameters, observations, and designs must have the same batch size")
    if observations.shape[1] != designs.shape[1] + 1:
        raise ValueError("observations must contain one more step than designs")
    if true_parameters.shape[0] == 0:
        raise ValueError("at least one trajectory is required")
    if true_parameters.shape[1] != likelihood.param_dim:
        raise ValueError(f"true_parameters must have trailing dimension {likelihood.param_dim}")
    if observations.shape[2] != likelihood.obs_dim:
        raise ValueError(f"observations must have trailing dimension {likelihood.obs_dim}")
    if designs.shape[2] != likelihood.design_dim:
        raise ValueError(f"designs must have trailing dimension {likelihood.design_dim}")
    if contrast_parameters.ndim != 2 or contrast_parameters.shape[1] != likelihood.param_dim:
        raise ValueError(f"contrast_parameters must have shape (K - 1, {likelihood.param_dim})")
    if contrast_parameters.shape[0] < 1:
        raise ValueError("at least one contrast parameter is required")
    if trajectory_batch_size <= 0 or parameter_batch_size <= 0:
        raise ValueError("batch sizes must be positive")

    num_parameter_samples = contrast_parameters.shape[0] + 1
    num_parameter_batches = (contrast_parameters.shape[0] + parameter_batch_size - 1) // parameter_batch_size
    padded_parameter_count = num_parameter_batches * parameter_batch_size
    parameter_padding = padded_parameter_count - contrast_parameters.shape[0]
    padded_contrasts = jnp.pad(
        contrast_parameters,
        ((0, parameter_padding), (0, 0)),
    ).reshape(num_parameter_batches, parameter_batch_size, likelihood.param_dim)
    valid_contrasts = (jnp.arange(padded_parameter_count) < contrast_parameters.shape[0]).reshape(
        num_parameter_batches,
        parameter_batch_size,
    )

    @jax.jit
    def evaluate_batch(
        batch_observations: Array,
        batch_designs: Array,
        batch_true_parameters: Array,
    ) -> Array:
        true_scores = path_log_likelihoods(
            likelihood,
            batch_observations,
            batch_designs,
            batch_true_parameters[:, None, :],
        )[:, 0]

        def accumulate_contrasts(
            running_logsumexp: Array,
            contrast_batch: tuple[Array, Array],
        ) -> tuple[Array, None]:
            parameters, valid = contrast_batch
            candidates = jnp.broadcast_to(
                parameters,
                (batch_true_parameters.shape[0], *parameters.shape),
            )
            scores = path_log_likelihoods(
                likelihood,
                batch_observations,
                batch_designs,
                candidates,
            )
            scores = jnp.where(valid[None, :], scores, -jnp.inf)
            return jnp.logaddexp(running_logsumexp, jax.nn.logsumexp(scores, axis=1)), None

        contrast_logsumexp, _ = jax.lax.scan(
            accumulate_contrasts,
            jnp.full_like(true_scores, -jnp.inf),
            (padded_contrasts, valid_contrasts),
        )
        denominator = jnp.logaddexp(true_scores, contrast_logsumexp)
        return true_scores - denominator + jnp.log(float(num_parameter_samples))

    pointwise_values = []
    for trajectory_start in range(0, true_parameters.shape[0], trajectory_batch_size):
        trajectory_stop = min(trajectory_start + trajectory_batch_size, true_parameters.shape[0])
        batch_observations = observations[trajectory_start:trajectory_stop]
        batch_designs = designs[trajectory_start:trajectory_stop]
        batch_true_parameters = true_parameters[trajectory_start:trajectory_stop]
        pointwise_values.append(
            evaluate_batch(
                batch_observations,
                batch_designs,
                batch_true_parameters,
            )
        )
    return jnp.concatenate(pointwise_values)


def estimate_log_report_gains_from_trajectories(
    likelihood: Likelihood,
    true_parameters: Array,
    observations: Array,
    designs: Array,
    prior_samples: Array,
    *,
    alphas: Sequence[float],
    objective: Objective = "sibson",
    prior: Prior | None = None,
    trajectory_batch_size: int = 64,
    parameter_batch_size: int = 256,
) -> Array:
    """Estimate the alpha-tilted minus nominal posterior log-density at the generating parameter on fixed paths.

    The posterior normalizers are Monte Carlo averages over ``prior_samples``, which exclude the generating parameter.

    Args:
        likelihood: Likelihood
            Observation model.
        true_parameters: Array
            Generating parameters, shape (N, param_dim).
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        prior_samples: Array
            Independent prior draws shared across alphas and trajectories, shape (K, param_dim).
        alphas: Sequence[float]
            Positive reporting robustness parameters.
        objective: Objective
            Sibson tempers only the likelihood; Arimoto tempers prior and likelihood.
        prior: Prior | None
            Prior whose density Arimoto requires; unused for Sibson.
        trajectory_batch_size: int
            Trajectories per evaluation batch.
        parameter_batch_size: int
            Prior samples per accumulation batch.

    Returns:
        Array
            Log gains, shape (len(alphas), N); exact zeros where alpha is one.
    """
    validate_objective(objective)
    prior_log_prob = None
    if objective == "arimoto":
        if prior is None:
            raise ValueError("Arimoto report evaluation requires the prior density")
        prior_log_prob = prior.log_prob
    true_parameters = jnp.asarray(true_parameters)
    observations = jnp.asarray(observations)
    designs = jnp.asarray(designs)
    prior_samples = jnp.asarray(prior_samples)
    alphas = tuple(map(float, alphas))
    if not alphas or any(not math.isfinite(alpha) or alpha <= 0.0 for alpha in alphas):
        raise ValueError("alphas must be nonempty, finite and positive")
    if true_parameters.ndim != 2 or true_parameters.shape[1] != likelihood.param_dim:
        raise ValueError("true_parameters must have shape (N, param_dim)")
    num_trajectories = true_parameters.shape[0]
    if num_trajectories == 0:
        raise ValueError("at least one trajectory is required")
    if observations.ndim != 3 or designs.ndim != 3:
        raise ValueError("observations and designs must be batched paths")
    if observations.shape != (num_trajectories, designs.shape[1] + 1, likelihood.obs_dim):
        raise ValueError("observations must have shape (N, T + 1, obs_dim)")
    if designs.shape[0] != num_trajectories or designs.shape[2] != likelihood.design_dim:
        raise ValueError("designs must have shape (N, T, design_dim)")
    if prior_samples.ndim != 2 or prior_samples.shape[1] != likelihood.param_dim or prior_samples.shape[0] == 0:
        raise ValueError("prior_samples must have nonempty shape (K, param_dim)")
    if trajectory_batch_size <= 0 or parameter_batch_size <= 0:
        raise ValueError("batch sizes must be positive")

    sample_count = prior_samples.shape[0]
    batch_count = (sample_count + parameter_batch_size - 1) // parameter_batch_size
    padded_count = batch_count * parameter_batch_size
    # Repeat a supported parameter for padding; mask its contribution below.
    samples = jnp.pad(prior_samples, ((0, padded_count - sample_count), (0, 0)), mode="edge")
    samples = samples.reshape(batch_count, parameter_batch_size, likelihood.param_dim)
    valid_samples = (jnp.arange(padded_count) < sample_count).reshape(batch_count, parameter_batch_size)
    exponents = jnp.asarray((1.0, *alphas))

    @jax.jit
    def evaluate_batch(batch_parameters, batch_observations, batch_designs):
        true_scores = path_log_likelihoods(likelihood, batch_observations, batch_designs, batch_parameters[:, None, :])[
            :, 0
        ]

        def accumulate(running, sample_batch):
            parameters, valid = sample_batch
            candidates = jnp.broadcast_to(parameters, (batch_parameters.shape[0], *parameters.shape))
            scores = path_log_likelihoods(likelihood, batch_observations, batch_designs, candidates)
            tempered_scores = exponents[:, None, None] * scores[None, :, :]
            if prior_log_prob is not None:
                tempered_scores += (exponents[:, None, None] - 1.0) * jax.vmap(prior_log_prob)(parameters)[
                    None, None, :
                ]
            tempered_scores = jnp.where(valid[None, None, :], tempered_scores, -jnp.inf)
            return jnp.logaddexp(running, jax.nn.logsumexp(tempered_scores, axis=-1)), None

        log_sums, _ = jax.lax.scan(
            accumulate,
            jnp.full((len(alphas) + 1, batch_parameters.shape[0]), -jnp.inf, dtype=true_scores.dtype),
            (samples, valid_samples),
        )
        # The shared log(sample_count) term cancels between normalizers.
        report_scores = (
            true_scores + jax.vmap(prior_log_prob)(batch_parameters) if prior_log_prob is not None else true_scores
        )
        gains = (exponents[1:, None] - 1.0) * report_scores[None, :] - log_sums[1:] + log_sums[:1]
        return jnp.where(exponents[1:, None] == 1.0, 0.0, gains)

    batches = []
    for start in range(0, num_trajectories, trajectory_batch_size):
        stop = min(start + trajectory_batch_size, num_trajectories)
        batches.append(evaluate_batch(true_parameters[start:stop], observations[start:stop], designs[start:stop]))
    return jnp.concatenate(batches, axis=1)


def log_report_gain(candidate_log_scores: Array, baseline_log_scores: Array) -> Array:
    """Return matched candidate-minus-baseline posterior log scores.

    Args:
        candidate_log_scores: Array
            Candidate posterior log scores.
        baseline_log_scores: Array
            Baseline posterior log scores of the same shape.

    Returns:
        Array
            Elementwise difference of the two scores.
    """
    candidate_log_scores = jnp.asarray(candidate_log_scores)
    baseline_log_scores = jnp.asarray(baseline_log_scores)
    if candidate_log_scores.shape != baseline_log_scores.shape:
        raise ValueError("candidate and baseline log scores must have the same shape")
    return candidate_log_scores - baseline_log_scores


def regret_gap_fraction(
    policy_values: Array,
    nominal_values: Array,
    oracle_values: Array,
    *,
    minimum_oracle_gap: float = 0.0,
) -> Array:
    """Return the fraction of the oracle-nominal regret gap recovered.

    Computes the ratio of matched means ``mean(policy - nominal) / mean(oracle - nominal)``.

    Args:
        policy_values: Array
            Per-trajectory policy metric, shape (N,).
        nominal_values: Array
            Matched nominal-policy metric, shape (N,).
        oracle_values: Array
            Matched oracle-policy metric, shape (N,).
        minimum_oracle_gap: float
            Oracle advantage that must be exceeded; otherwise the result is NaN.

    Returns:
        Array
            Scalar recovered fraction, or NaN.
    """
    policy_values = jnp.asarray(policy_values)
    nominal_values = jnp.asarray(nominal_values)
    oracle_values = jnp.asarray(oracle_values)
    if policy_values.ndim != 1:
        raise ValueError("metric samples must be one-dimensional")
    if policy_values.shape != nominal_values.shape or policy_values.shape != oracle_values.shape:
        raise ValueError("policy, nominal, and oracle samples must have the same shape")
    if policy_values.size == 0:
        raise ValueError("metric samples must be nonempty")
    if minimum_oracle_gap < 0.0:
        raise ValueError("minimum_oracle_gap must be nonnegative")
    numerator = jnp.mean(policy_values - nominal_values)
    denominator = jnp.mean(oracle_values - nominal_values)
    return jnp.where(
        denominator > minimum_oracle_gap,
        numerator / denominator,
        jnp.nan,
    )
