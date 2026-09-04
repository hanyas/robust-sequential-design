"""Model-independent evaluation utilities for sequential experimental design."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.policy.types import PoolingPolicy
from robayesed.types import Likelihood
from robayesed.types import Prior


class Trajectories(NamedTuple):
    """Parameters and batch-major trajectories used for policy evaluation."""

    parameters: Array
    observations: Array
    designs: Array


def simulate_trajectories(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: PoolingPolicy,
    *,
    num_trajectories: int,
    num_time_steps: int,
    stochastic: bool,
) -> Trajectories:
    """Generate parameters and pooling-policy-controlled trajectories."""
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
    """Evaluate every parameter sample against its associated trajectory."""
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

    The first column must correspond to each trajectory's generating
    parameter. Remaining columns contain contrast-parameter likelihoods.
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

    The returned array has shape (num_trajectories,). Its mean estimates the
    policy's expected sPCE under the supplied prior and likelihood.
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


def estimate_spce(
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
    """Return the mean sequential prior-contrastive estimate for a policy."""
    return jnp.mean(
        estimate_pointwise_spce(
            rng_key=rng_key,
            prior=prior,
            likelihood=likelihood,
            policy=policy,
            num_trajectories=num_trajectories,
            num_parameter_samples=num_parameter_samples,
            num_time_steps=num_time_steps,
            stochastic=stochastic,
        )
    )


def log_report_gain(candidate_log_scores: Array, baseline_log_scores: Array) -> Array:
    """Return matched candidate-minus-baseline posterior log scores."""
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
    r"""Return the fraction of the oracle--nominal regret gap recovered.

    This computes a ratio of matched sample means,

    mean(policy - nominal) / mean(oracle - nominal),

    rather than a mean of trajectory-wise ratios. It returns NaN unless the
    estimated oracle advantage is greater than minimum_oracle_gap.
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
