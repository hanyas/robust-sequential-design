import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.inference.statistics import weighted_covariance
from robayesed.inference.statistics import weighted_moments
from robayesed.proposal import make_cov_proposal


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0, 0.0]])
def test_degenerate_cloud_has_zero_covariance_and_finite_regularized_proposals(weights):
    weights = jnp.asarray(weights)
    particles = jnp.arange(weights.size * 2, dtype=jnp.float32).reshape(-1, 2)
    np.testing.assert_array_equal(weighted_covariance(particles, weights), jnp.zeros((2, 2)))
    mean, chol = weighted_moments(particles, weights, scale=1.0, jitter=1e-4)
    np.testing.assert_allclose(mean, particles[0])
    np.testing.assert_allclose(chol, jnp.eye(2) * 0.01)
    proposals = make_cov_proposal()(jax.random.PRNGKey(0), particles, weights)
    assert jnp.all(jnp.isfinite(proposals))


def test_weighted_covariance_agrees_with_numpy():
    particles = np.array([[1.0, 2.0], [3.0, 1.0], [0.0, 4.0], [2.0, -2.0]])
    weights = np.array([0.1, 0.2, 0.4, 0.3])
    expected = np.cov(particles, rowvar=False, aweights=weights)
    np.testing.assert_allclose(weighted_covariance(jnp.asarray(particles), jnp.asarray(weights)), expected, rtol=2e-6)
