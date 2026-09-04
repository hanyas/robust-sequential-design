"""IBIS support for the linear Gaussian-mixture contamination prior."""

from __future__ import annotations

import distrax
import jax
import jax.numpy as jnp
from jax import random

from robayesed.envs import GaussianMixturePrior
from robayesed.envs import SMCBeliefDynamics
from robayesed.envs import create_linear_mixture_bamdp
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal

NOMINAL_MEAN = jnp.array([14.7, 0.0, 3.0])
CONTAMINATION_MEAN = jnp.array([14.7, -1.0, 6.5])
PRIOR_STD = jnp.full(3, jnp.sqrt(0.1))


def _mixture_env(weight: float = 0.2, particles: int = 64):
    return create_linear_mixture_bamdp(
        kernel=create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=0.5),
            num_moves=1,
        ),
        contamination_weight=weight,
        num_particles=particles,
        prior_mean=NOMINAL_MEAN,
        prior_std=PRIOR_STD,
        contamination_mean=CONTAMINATION_MEAN,
        contamination_std=PRIOR_STD,
    )


def test_mixture_prior_sampling_and_log_density() -> None:
    weight = 0.2
    prior = _mixture_env(weight=weight).dynamics.prior
    assert isinstance(prior, GaussianMixturePrior)

    samples = prior.sample(random.PRNGKey(5), sample_shape=(50_000,))
    estimated_weight = jnp.mean(samples[:, 2] > 4.75)
    assert jnp.isclose(estimated_weight, weight, atol=0.01)

    theta = jnp.array([14.6, -0.8, 6.2])
    component_log_probs = jax.vmap(
        lambda mean, cov: distrax.MultivariateNormalFullCovariance(
            loc=mean,
            covariance_matrix=cov,
        ).log_prob(theta)
    )(prior.means, prior.covs)
    expected = jax.nn.logsumexp(prior.log_weights + component_log_probs)
    assert jnp.allclose(prior.log_prob(theta), expected)


def test_mixture_environment_uses_ibis_and_updates_finitely() -> None:
    env = _mixture_env(particles=64)
    assert isinstance(env.dynamics, SMCBeliefDynamics)

    batch_size = 4
    keys = random.split(random.PRNGKey(11), batch_size)
    beliefs = jax.vmap(env.dynamics.init_belief)(keys)
    observations = jnp.zeros((batch_size, 2))
    designs = jnp.full((batch_size, 1), 0.2)
    next_observations = env.dynamics.sample(
        rng_key=random.split(random.PRNGKey(12), batch_size),
        alpha=1.0,
        belief=beliefs,
        observation=observations,
        design=designs,
    )
    rewards = env.reward_fn(1.0, next_observations, beliefs, observations, designs)
    observation_paths = jnp.stack([observations, next_observations], axis=1)
    design_paths = designs[:, None, :]
    next_beliefs, _ = env.dynamics.update_belief(
        rng_key=random.split(random.PRNGKey(13), batch_size),
        alpha=1.0,
        belief=beliefs,
        observations=observation_paths,
        designs=design_paths,
        time_index=1,
    )

    assert next_observations.shape == (batch_size, 2)
    assert jnp.all(jnp.isfinite(rewards))
    assert jnp.all(jnp.isfinite(next_beliefs.particles))
    assert jnp.allclose(jnp.sum(next_beliefs.weights, axis=-1), 1.0)
