"""Evaluation utilities for sequential experimental-design policies."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.inference.tilting import log_alpha_target
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.policy.pooling import UniformPoolingPolicy
from robayesed.types import Likelihood
from robayesed.types import Prior

EvaluationPolicy = GaussPoolingPolicy | UniformPoolingPolicy


def _simulate_trajectories(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: EvaluationPolicy,
    *,
    num_trajectories: int,
    num_time_steps: int,
    stochastic: bool,
) -> tuple[Array, Array, Array]:
    """Generate parameters and policy-controlled trajectories."""
    rng_key = random.key_data(keys=rng_key)
    parameter_key, initial_key, rollout_key = random.split(key=rng_key, num=3)
    parameters = prior.sample(
        rng_key=parameter_key,
        sample_shape=(num_trajectories,),
    )
    initial_observations = jax.vmap(fun=likelihood.init)(random.split(key=initial_key, num=num_trajectories))
    observations = jnp.zeros(shape=(num_trajectories, num_time_steps + 1, likelihood.obs_dim))
    observations = observations.at[:, 0].set(initial_observations)
    designs = jnp.zeros(shape=(num_trajectories, num_time_steps, likelihood.design_dim))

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
    return parameters, observations, designs


def _path_log_likelihoods(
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


def sample_spce_utilities(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: EvaluationPolicy,
    *,
    num_trajectories: int,
    num_parameter_samples: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> Array:
    """Sample one sequential prior-contrastive utility per trajectory.

    Args:
        rng_key: Array
            Random key for parameters, trajectories, and prior contrasts.
        prior: Prior
            Distribution used to sample true and contrastive parameters.
        likelihood: Likelihood
            Observation model used for simulation and likelihood evaluation.
        policy: EvaluationPolicy
            Pooling policy used to select designs.
        num_trajectories: int
            Number of independently simulated trajectories.
        num_parameter_samples: int
            Number of prior samples used for each contrastive estimate.
        num_time_steps: int
            Number of sequential design steps in each trajectory.
        stochastic: bool
            Whether to sample designs. If false, use policy means.

    Returns:
        Array
            One sPCE utility for each simulated trajectory.
    """
    contrast_key, rollout_key = random.split(key=rng_key, num=2)
    true_parameters, observations, designs = _simulate_trajectories(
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
        sample_shape=(
            num_trajectories,
            num_parameter_samples - 1,
        ),
    )
    candidate_parameters = jnp.concatenate(
        arrays=[true_parameters[:, None], contrast_parameters],
        axis=1,
    )
    log_likelihoods = _path_log_likelihoods(
        likelihood=likelihood,
        observations=observations,
        designs=designs,
        parameters=candidate_parameters,
    )
    return log_likelihoods[:, 0] - jax.nn.logsumexp(a=log_likelihoods, axis=1) + jnp.log(num_parameter_samples)


def estimate_spce(
    rng_key: Array,
    prior: Prior,
    likelihood: Likelihood,
    policy: EvaluationPolicy,
    *,
    num_trajectories: int,
    num_parameter_samples: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> Array:
    """Estimate sequential prior-contrastive evidence for a policy.

    Args:
        rng_key: Array
            Random key for the Monte Carlo estimate.
        prior: Prior
            Distribution used to sample true and contrastive parameters.
        likelihood: Likelihood
            Observation model used for simulation and likelihood evaluation.
        policy: EvaluationPolicy
            Pooling policy used to select designs.
        num_trajectories: int
            Number of independently simulated trajectories.
        num_parameter_samples: int
            Number of prior samples used for each contrastive estimate.
        num_time_steps: int
            Number of sequential design steps in each trajectory.
        stochastic: bool
            Whether to sample designs. If false, use policy means.

    Returns:
        Array
            Scalar sPCE estimate.
    """
    utilities = sample_spce_utilities(
        rng_key=rng_key,
        prior=prior,
        likelihood=likelihood,
        policy=policy,
        num_trajectories=num_trajectories,
        num_parameter_samples=num_parameter_samples,
        num_time_steps=num_time_steps,
        stochastic=stochastic,
    )
    return jnp.mean(a=utilities)


def estimate_robust_posterior_log_score(
    rng_key: Array,
    inference_likelihood: Likelihood,
    inference_prior: Prior,
    data_likelihood: Likelihood,
    data_prior: Prior,
    *,
    policy: EvaluationPolicy,
    alpha: float,
    num_trajectories: int,
    num_parameter_samples: int,
    num_time_steps: int,
) -> Array:
    r"""Estimate the robust posterior log score of the true parameter.

    The posterior is defined by ``inference_prior`` and
    ``inference_likelihood``:

    .. math::

        q_\alpha(\theta \mid x, \xi) \propto
        p_0(\theta) p(x \mid \xi, \theta)^\alpha.

    Args:
        rng_key: Array
            Random key for trajectories and normalizer samples.
        inference_likelihood: Likelihood
            Observation model defining the alpha-tilted posterior.
        inference_prior: Prior
            Parameter prior defining the alpha-tilted posterior.
        data_likelihood: Likelihood
            Observation model used to generate evaluation trajectories.
        data_prior: Prior
            Parameter prior used to generate evaluation trajectories.
        policy: EvaluationPolicy
            Pooling policy used to select designs.
        alpha: float
            Positive likelihood-tempering parameter.
        num_trajectories: int
            Number of independently simulated trajectories.
        num_parameter_samples: int
            Number of prior samples used to estimate each normalizer.
        num_time_steps: int
            Number of sequential design steps in each trajectory.

    Returns:
        Array
            Scalar mean log score.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")

    normalizer_key, rollout_key = random.split(key=rng_key, num=2)
    true_parameters, observations, designs = _simulate_trajectories(
        rng_key=rollout_key,
        likelihood=data_likelihood,
        prior=data_prior,
        policy=policy,
        num_trajectories=num_trajectories,
        num_time_steps=num_time_steps,
        stochastic=True,
    )
    scores = (
        jax.vmap(
            fun=log_alpha_target,
            in_axes=(None, None, None, 0, 0, 0, None),
        )(
            alpha,
            inference_prior,
            inference_likelihood,
            true_parameters,
            observations,
            designs,
            num_time_steps,
        )[0]
        - jax.nn.logsumexp(
            a=alpha
            * _path_log_likelihoods(
                likelihood=inference_likelihood,
                observations=observations,
                designs=designs,
                parameters=inference_prior.sample(
                    rng_key=normalizer_key,
                    sample_shape=(num_trajectories, num_parameter_samples),
                ),
            ),
            axis=1,
        )
        + jnp.log(num_parameter_samples)
    )
    return jnp.mean(a=scores)
