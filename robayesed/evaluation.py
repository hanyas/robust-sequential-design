"""Evaluation utilities for sequential experimental design policies."""

from __future__ import annotations

import jax
from jax import random
import jax.numpy as jnp

from robayesed.envs.types import SSM
from robayesed.policy.types import PoolingPolicy


def spce(
    rng_key: jax.Array,
    task: SSM,
    policy: PoolingPolicy,
    *,
    num_episodes: int,
    num_prior_samples: int,
    num_time_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Estimate a policy's sequential prior-contrastive evidence.

    Args:
        rng_key: JAX random key for the Monte Carlo estimate.
        task: State-space task defining the prior and observation likelihood.
        policy: Pooling policy to roll out on ``task``.
        num_episodes: Number of independent policy rollouts.
        num_prior_samples: Number of candidate parameters per rollout,
            including the true parameter.
        num_time_steps: Number of sequential design and observation steps.

    Returns:
        A pair containing the sPCE estimate and its Monte Carlo standard error
        across the independent policy rollouts.
    """
    likelihood = task.likelihood

    rng_key, theta_key, contrast_key, init_key, rollout_key = random.split(rng_key, 5)
    true_theta = task.prior.sample(theta_key, (num_episodes,))
    contrast_theta = task.prior.sample(contrast_key, (num_episodes, num_prior_samples - 1))
    candidate_theta = jnp.concatenate([true_theta[:, None], contrast_theta], axis=1)

    init_obs = jax.vmap(likelihood.init)(random.split(init_key, num_episodes))
    observations = jnp.zeros((num_episodes, num_time_steps + 1, task.obs_dim)).at[:, 0].set(init_obs)
    designs = jnp.zeros((num_episodes, num_time_steps, task.design_dim))

    def rollout_step(carry, time_index):
        observations, designs, key = carry
        key, design_key, observation_key = random.split(key, 3)
        mask = (jnp.arange(num_time_steps) < time_index).astype(designs.dtype)
        _, design, _ = policy.sample(design_key, observations, designs, mask)
        current_obs = observations[:, time_index]
        next_obs = jax.vmap(likelihood.sample)(
            random.split(observation_key, num_episodes),
            true_theta,
            current_obs,
            design,
        )
        return (
            observations.at[:, time_index + 1].set(next_obs),
            designs.at[:, time_index].set(design),
            key,
        ), None

    (observations, designs, _), _ = jax.lax.scan(
        rollout_step,
        (observations, designs, rollout_key),
        jnp.arange(num_time_steps),
    )

    def log_likelihood_at_step(next_obs, parameters, current_obs, design):
        return jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_obs,
            parameters,
            current_obs,
            design,
        )

    log_likelihoods = jnp.zeros((num_episodes, num_prior_samples))
    for time_index in range(num_time_steps):
        log_likelihoods += jax.vmap(log_likelihood_at_step)(
            observations[:, time_index + 1],
            candidate_theta,
            observations[:, time_index],
            designs[:, time_index],
        )

    utilities = log_likelihoods[:, 0] - jax.nn.logsumexp(log_likelihoods, axis=1) + jnp.log(num_prior_samples)
    estimate = jnp.mean(utilities)
    standard_error = jnp.std(utilities, ddof=1) / jnp.sqrt(num_episodes)
    return estimate, standard_error
