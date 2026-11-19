"""Likelihood masking and an analytic posterior check for Langevin moves."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.envs.models.linear import GaussianPrior
from robayesed.inference import create_mala_kernel
from robayesed.inference import log_path_likelihood
from robayesed.types import SMCBelief


class ScalarGaussianLikelihood:
    obs_dim = design_dim = param_dim = 1

    def init(self, rng_key):
        return jnp.zeros(self.obs_dim)

    def sample(self, rng_key, theta, observations, design):
        return theta * design + jax.random.normal(rng_key, (self.obs_dim,))

    def log_prob(self, next_observations, theta, observations, design):
        return -0.5 * jnp.sum((next_observations - theta * design) ** 2) - 0.5 * jnp.log(2 * jnp.pi)


@pytest.mark.parametrize("length", [0, 1])
def test_unused_likelihood_cache_cannot_poison_parameter_gradients(length):
    likelihood = ScalarGaussianLikelihood()
    observations = jnp.array([[0.0], [1.0], [jnp.nan]])
    if length == 0:
        observations = observations.at[1].set(jnp.nan)
    designs = jnp.ones((2, 1))
    objective = lambda theta: log_path_likelihood(likelihood, theta, observations, designs, length)
    value, gradient = jax.jit(jax.value_and_grad(objective))(jnp.array([0.2]))
    assert jnp.isfinite(value)
    np.testing.assert_allclose(gradient, [0.8 if length else 0.0], atol=1e-6)


def test_mala_preserves_a_tempered_gaussian_posterior_and_cached_densities():
    prior = GaussianPrior(jnp.zeros(1), jnp.eye(1))
    likelihood = ScalarGaussianLikelihood()
    alpha, y, n = 0.5, 2.0, 8192
    variance = 1 / (1 + alpha)
    mean = alpha * y * variance
    particles = mean + jnp.sqrt(variance) * jax.random.normal(jax.random.PRNGKey(12), (n, 1))
    observations = jnp.array([[0.0], [y], [jnp.nan]])
    designs = jnp.ones((2, 1))
    log_prior = jax.vmap(prior.log_prob)(particles)
    log_likelihood = jax.vmap(lambda theta: likelihood.log_prob(observations[1], theta, observations[0], designs[0]))
    belief = SMCBelief(
        particles, jnp.full(n, -jnp.log(n)), jnp.full(n, 1 / n), jnp.arange(n), log_prior, log_likelihood(particles)
    )
    moved, acceptance = create_mala_kernel(step_size=0.9, num_moves=3).apply(
        jax.random.PRNGKey(42), alpha, prior, likelihood, belief, observations, designs, 1,
        objective="sibson",
    )
    assert 0.4 < float(acceptance) < 1.0
    np.testing.assert_allclose(moved.particles.mean(), mean, atol=0.035)
    np.testing.assert_allclose(moved.particles.var(), variance, atol=0.04)
    np.testing.assert_allclose(moved.log_prior, jax.vmap(prior.log_prob)(moved.particles), atol=2e-6)
    np.testing.assert_allclose(moved.cumulative_loglik, log_likelihood(moved.particles), atol=2e-6)
