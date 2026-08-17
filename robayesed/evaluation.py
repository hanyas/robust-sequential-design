"""Evaluation utilities for sequential experimental design policies."""

from __future__ import annotations

import jax
from jax import random
import jax.numpy as jnp

from robayesed.envs.types import SSM
from robayesed.inference.tilting import log_alpha_target
from robayesed.policy.types import PoolingPolicy


def _policy_rollout(
    rng_key: jax.Array,
    task: SSM,
    policy: PoolingPolicy,
    *,
    num_episodes: int,
    num_time_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate true parameters and policy-controlled trajectories."""
    rng_key, theta_key, init_key, rollout_key = random.split(rng_key, 4)
    true_theta = task.prior.sample(theta_key, (num_episodes,))

    init_obs = jax.vmap(task.likelihood.init)(random.split(init_key, num_episodes))
    observations = jnp.zeros((num_episodes, num_time_steps + 1, task.obs_dim)).at[:, 0].set(init_obs)
    designs = jnp.zeros((num_episodes, num_time_steps, task.design_dim))

    def rollout_step(carry, time_index):
        observations, designs, key = carry
        key, design_key, observation_key = random.split(key, 3)
        mask = (jnp.arange(num_time_steps) < time_index).astype(designs.dtype)
        _, design, _ = policy.sample(design_key, observations, designs, mask)
        current_obs = observations[:, time_index]
        next_obs = jax.vmap(task.likelihood.sample)(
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
    return true_theta, observations, designs


def _path_log_likelihoods(
    likelihood,
    observations: jax.Array,
    designs: jax.Array,
    parameters: jax.Array,
) -> jax.Array:
    """Evaluate path log likelihoods for episode-specific parameter samples."""
    num_episodes, num_samples = parameters.shape[:2]
    log_likelihoods = jnp.zeros((num_episodes, num_samples))

    def log_likelihood_at_step(next_obs, episode_parameters, current_obs, design):
        return jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_obs,
            episode_parameters,
            current_obs,
            design,
        )

    for time_index in range(designs.shape[1]):
        log_likelihoods += jax.vmap(log_likelihood_at_step)(
            observations[:, time_index + 1],
            parameters,
            observations[:, time_index],
            designs[:, time_index],
        )
    return log_likelihoods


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
    utilities = spce_utilities(
        rng_key,
        task,
        policy,
        num_episodes=num_episodes,
        num_prior_samples=num_prior_samples,
        num_time_steps=num_time_steps,
    )
    estimate = jnp.mean(utilities)
    standard_error = jnp.std(utilities, ddof=1) / jnp.sqrt(num_episodes)
    return estimate, standard_error


def spce_utilities(
    rng_key: jax.Array,
    task: SSM,
    policy: PoolingPolicy,
    *,
    num_episodes: int,
    num_prior_samples: int,
    num_time_steps: int,
) -> jax.Array:
    """Return one sequential prior-contrastive utility per rollout.

    This lower-level form of :func:`spce` is useful when comparing policies:
    the two utility vectors can be differenced before calculating a Monte
    Carlo standard error for the policy gap.
    """
    likelihood = task.likelihood

    rng_key, contrast_key, rollout_key = random.split(rng_key, 3)
    true_theta, observations, designs = _policy_rollout(
        rollout_key,
        task,
        policy,
        num_episodes=num_episodes,
        num_time_steps=num_time_steps,
    )
    contrast_theta = task.prior.sample(contrast_key, (num_episodes, num_prior_samples - 1))
    candidate_theta = jnp.concatenate([true_theta[:, None], contrast_theta], axis=1)
    log_likelihoods = _path_log_likelihoods(likelihood, observations, designs, candidate_theta)
    return log_likelihoods[:, 0] - jax.nn.logsumexp(log_likelihoods, axis=1) + jnp.log(num_prior_samples)


def robust_posterior_log_score(
    rng_key: jax.Array,
    posterior_task: SSM,
    data_task: SSM,
    policy: PoolingPolicy,
    *,
    alpha: float,
    num_episodes: int,
    num_prior_samples: int,
    num_time_steps: int,
) -> tuple[jax.Array, jax.Array]:
    r"""Estimate the robust posterior log score of the true parameter.

    The posterior is the alpha-tilted posterior under ``posterior_task``:

    .. math::

        q_\alpha(\theta \mid x, \xi) \propto
        p_0(\theta) p(x \mid \xi, \theta)^\alpha.

    Trajectories are generated under ``data_task``.  This separation makes the
    function useful for misspecification experiments: the posterior remains
    the trained model while the data-generating likelihood changes.  The
    posterior normalizer is estimated with ``num_prior_samples`` independent
    draws from ``posterior_task.prior``.  The returned standard error is over
    the independent generated trajectories.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")

    rng_key, contrast_key, rollout_key = random.split(rng_key, 3)
    true_theta, observations, designs = _policy_rollout(
        rollout_key,
        data_task,
        policy,
        num_episodes=num_episodes,
        num_time_steps=num_time_steps,
    )
    contrast_theta = posterior_task.prior.sample(
        contrast_key,
        (num_episodes, num_prior_samples),
    )

    log_target, _, _ = jax.vmap(
        log_alpha_target,
        in_axes=(None, None, None, 0, 0, 0, None),
    )(
        alpha,
        posterior_task.prior,
        posterior_task.likelihood,
        true_theta,
        observations,
        designs,
        num_time_steps,
    )
    contrast_log_likelihood = _path_log_likelihoods(
        posterior_task.likelihood,
        observations,
        designs,
        contrast_theta,
    )
    log_normalizer = jax.nn.logsumexp(alpha * contrast_log_likelihood, axis=1)
    log_normalizer -= jnp.log(num_prior_samples)
    scores = log_target - log_normalizer
    estimate = jnp.mean(scores)
    standard_error = jnp.std(scores, ddof=1) / jnp.sqrt(num_episodes)
    return estimate, standard_error
