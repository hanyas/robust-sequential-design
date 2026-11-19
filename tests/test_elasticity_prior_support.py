"""Regression checks for finite-precision CES prior draws."""

import jax
import jax.numpy as jnp
import numpy as np

from robayesed.envs.models.elasticity import ElasticityPrior
from robayesed.inference.ibis import initialize_smc_belief


def test_rounded_rho_endpoints_have_finite_prior_density(monkeypatch):
    class EndpointDistribution:
        def sample(self, *, seed, sample_shape):
            assert sample_shape == (2,)
            return jnp.asarray([0.01, 1.0], dtype=jnp.float32)

    prior = ElasticityPrior()
    with monkeypatch.context() as patch:
        patch.setattr(ElasticityPrior, "_rho_dist", lambda self: EndpointDistribution())
        theta = prior.sample(jax.random.PRNGKey(0), (2,))
    assert np.all(np.asarray(theta[:, 0]) > np.float32(0.01))
    assert np.all(np.asarray(theta[:, 0]) < 1.0)
    assert np.all(np.isfinite(prior.log_prob(theta)))


def test_ces_pilot_failure_key_has_finite_smc_initialization():
    # Seed 51, rollout epoch 994, environment 32: particle 288 rounded to
    # rho=1.0 before the support fix and poisoned a replay update at epoch 996.
    key = jnp.asarray([656428348, 1930231501], dtype=jnp.uint32)
    prior = ElasticityPrior()
    particles = jax.jit(lambda k: prior.sample(k, (512,)))(key)
    assert np.all(np.isfinite(prior.log_prob(particles)))
    belief = initialize_smc_belief(key, prior, 512)
    assert np.all(np.isfinite(belief.weights))
