"""Sampling and density checks for reusable parameter priors."""

import distrax
import jax
import jax.numpy as jnp
from jax import random

from robayesed.envs.priors import GaussianMixturePrior


def test_mixture_prior_sampling_and_log_density() -> None:
    weight = 0.2
    prior = GaussianMixturePrior(
        log_weights=jnp.log(jnp.array([1 - weight, weight])),
        means=jnp.array([[-2.0], [2.0]]),
        covs=jnp.array([[[0.16]], [[0.16]]]),
    )
    samples = prior.sample(random.PRNGKey(5), sample_shape=(50_000,))
    estimated_weight = jnp.mean(samples[:, 0] > 0)
    assert jnp.isclose(estimated_weight, weight, atol=0.01)

    theta = jnp.array([1.7])
    component_log_probs = jax.vmap(
        lambda mean, cov: distrax.MultivariateNormalFullCovariance(
            loc=mean,
            covariance_matrix=cov,
        ).log_prob(theta)
    )(prior.means, prior.covs)
    expected = jax.nn.logsumexp(prior.log_weights + component_log_probs)
    assert jnp.allclose(prior.log_prob(theta), expected)
