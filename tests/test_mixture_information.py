"""Conjugate mixture information checked against independent integrals."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

from robayesed.evaluation.mixture import information_gain_increments


class ScalarLikelihood(NamedTuple):
    noise: float = 0.7
    obs_dim: int = 1
    param_dim: int = 1
    design_dim: int = 1

    def statistics(self, observation, design):
        return design.reshape(1, 1), jnp.zeros(1), jnp.array([[self.noise]])


@pytest.mark.parametrize("separation", [0.0, 0.6, 5.0])
def test_mixture_increments_equal_marginal_kl_with_overlapping_components(separation):
    weights = np.array([0.4, 0.6])
    means, variances = np.array([0.0, separation]), np.array([0.5, 1.7])
    y, design, noise = 1.1, 0.8, 0.7
    log_marginal = logsumexp(np.log(weights) + norm.logpdf(y, design * means, np.sqrt(noise + design**2 * variances)))

    def integrand(theta):
        prior = np.sum(weights * norm.pdf(theta, means, np.sqrt(variances)))
        log_likelihood = norm.logpdf(y, design * theta, np.sqrt(noise))
        posterior = prior * np.exp(log_likelihood - log_marginal)
        return posterior * (log_likelihood - log_marginal)

    expected, error = quad(integrand, -15, separation + 15, epsabs=1e-11)
    assert error < 1e-8
    with jax.enable_x64(True):
        actual = information_gain_increments(
            ScalarLikelihood(),
            jnp.array([[[0.0], [y]]]),
            jnp.array([[[design]]]),
            log_weights=jnp.log(weights),
            means=jnp.asarray(means[:, None]),
            covariances=jnp.asarray(variances[:, None, None]),
        )
    np.testing.assert_allclose(actual.total[0, 0], expected, atol=1e-11)
    np.testing.assert_allclose(actual.log_predictive[0, 0], log_marginal, atol=1e-11)
    np.testing.assert_allclose(actual.total, actual.component + actual.within_components, atol=1e-12)


def test_single_gaussian_expectation_is_logdet_information_and_duplicate_components_agree():
    points, weights = np.polynomial.hermite.hermgauss(20)
    mean, variance, design, noise = 0.2, 1.3, 0.9, 0.7
    ys = design * mean + np.sqrt(2 * (noise + design**2 * variance)) * points
    with jax.enable_x64(True):
        kwargs = dict(
            likelihood=ScalarLikelihood(),
            observations=jnp.stack([jnp.zeros_like(jnp.asarray(ys)), jnp.asarray(ys)], axis=1)[..., None],
            designs=jnp.full((len(ys), 1, 1), design),
        )
        single = information_gain_increments(
            **kwargs, log_weights=jnp.array([0.0]), means=jnp.array([[mean]]), covariances=jnp.array([[[variance]]])
        )
        duplicate = information_gain_increments(
            **kwargs,
            log_weights=jnp.log(jnp.array([0.3, 0.7])),
            means=jnp.array([[mean], [mean]]),
            covariances=jnp.array([[[variance]], [[variance]]]),
        )
    expected = 0.5 * np.log1p(design**2 * variance / noise)
    np.testing.assert_allclose(np.dot(weights, np.asarray(single.total[:, 0])) / np.sqrt(np.pi), expected, atol=1e-12)
    np.testing.assert_allclose(single.total, duplicate.total, atol=1e-12)
    np.testing.assert_allclose(duplicate.component, 0, atol=1e-12)


def test_adaptive_sequential_predictive_equals_direct_joint_mixture_density():
    observations = np.array([[[0.0], [0.3], [-1.1], [0.8]], [[0.0], [-0.7], [0.4], [1.2]]])
    designs = 0.6 + np.tanh(observations[:, :-1])
    means, variances, weights = np.array([-0.4, 1.2]), np.array([0.8, 1.9]), np.array([0.25, 0.75])
    expected = []
    from scipy.stats import multivariate_normal

    for obs, des in zip(observations, designs):
        x = des[:, 0]
        component_logs = [
            multivariate_normal.logpdf(obs[1:, 0], mean=x * m, cov=0.7 * np.eye(3) + v * np.outer(x, x))
            for m, v in zip(means, variances)
        ]
        expected.append(logsumexp(np.log(weights) + component_logs))
    with jax.enable_x64(True):
        result = jax.jit(
            lambda obs, des: information_gain_increments(
                ScalarLikelihood(),
                obs,
                des,
                log_weights=jnp.log(jnp.asarray(weights)),
                means=jnp.asarray(means[:, None]),
                covariances=jnp.asarray(variances[:, None, None]),
            )
        )(jnp.asarray(observations), jnp.asarray(designs))
    np.testing.assert_allclose(np.asarray(result.log_predictive).sum(axis=1), expected, atol=1e-11)
    assert np.asarray(result.total).min() >= -1e-12


def test_component_information_is_included_for_separated_means():
    with jax.enable_x64(True):
        result = information_gain_increments(
            ScalarLikelihood(noise=0.01),
            jnp.array([[[0.0], [4.0]]]),
            jnp.ones((1, 1, 1)),
            log_weights=jnp.log(jnp.array([0.5, 0.5])),
            means=jnp.array([[-4.0], [4.0]]),
            covariances=jnp.array([[[0.01]], [[0.01]]]),
        )
    np.testing.assert_allclose(result.component, np.log(2), atol=1e-12)
    assert float(result.total[0, 0]) > float(result.within_components[0, 0])


def test_matrix_update_matches_parameter_space_gaussian_kl():
    class MatrixLikelihood:
        obs_dim = param_dim = 2
        design_dim = 1

        def statistics(self, observation, design):
            return jnp.array([[0.4, 1.2], [-0.8, 0.3]]), jnp.zeros(2), jnp.array([[0.7, 0.1], [0.1, 0.4]])

    H, _, R = map(np.asarray, MatrixLikelihood().statistics(None, None))
    means = np.array([[0.1, -0.7], [1.5, 0.4]])
    covs = np.array([[[1.0, 0.2], [0.2, 0.7]], [[0.6, -0.1], [-0.1, 1.3]]])
    weights, y = np.array([0.4, 0.6]), np.array([0.9, -1.2])
    from scipy.stats import multivariate_normal

    predictive = np.array([multivariate_normal.logpdf(y, H @ m, R + H @ c @ H.T) for m, c in zip(means, covs)])
    post_weights = np.exp(np.log(weights) + predictive - logsumexp(np.log(weights) + predictive))
    gaussian_kls = []
    for m, c in zip(means, covs):
        post_c = np.linalg.inv(np.linalg.inv(c) + H.T @ np.linalg.solve(R, H))
        post_m = post_c @ (np.linalg.solve(c, m) + H.T @ np.linalg.solve(R, y))
        delta = post_m - m
        gaussian_kls.append(
            0.5
            * (
                np.trace(np.linalg.solve(c, post_c))
                + delta @ np.linalg.solve(c, delta)
                - 2
                + np.linalg.slogdet(c)[1]
                - np.linalg.slogdet(post_c)[1]
            )
        )
    expected = np.dot(post_weights, gaussian_kls) + np.sum(post_weights * np.log(post_weights / weights))
    with jax.enable_x64(True):
        result = information_gain_increments(
            MatrixLikelihood(),
            jnp.array([[np.zeros(2), y]]),
            jnp.ones((1, 1, 1)),
            log_weights=jnp.log(jnp.asarray(weights)),
            means=jnp.asarray(means),
            covariances=jnp.asarray(covs),
        )
    np.testing.assert_allclose(result.total[0, 0], expected, atol=1e-7)
