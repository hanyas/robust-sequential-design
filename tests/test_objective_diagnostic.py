"""Check the diagnostic against exact experiments and integration identities."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.studies.linear_prior_contamination.objective_diagnostic import bootstrap_objectives
from experiments.studies.linear_prior_contamination.objective_diagnostic import gaussian_reference_returns
from experiments.studies.linear_prior_contamination.objective_diagnostic import objective_from_returns
from experiments.studies.linear_prior_contamination.objective_diagnostic import quadrature_returns
from experiments.studies.linear_prior_contamination.objective_diagnostic import replay_ibis_returns
from experiments.studies.linear_prior_contamination.objective_diagnostic import sibson_returns
from robayesed.envs.dynamics import SMCBeliefDynamics


@pytest.mark.parametrize("alpha", [0.8, 0.85, 0.9])
def test_common_objective_matches_exact_adaptive_channel(alpha):
    prior = np.array([0.3, 0.7])
    success = np.array([[0.1, 0.75], [0.6, 0.95]])
    paths = []
    for first, second in product((0, 1), repeat=2):
        p_first = success[0] if first else 1 - success[0]
        p_second = success[first] if second else 1 - success[first]
        paths.append(p_first * p_second)
    channel = np.asarray(paths)
    predictive = channel @ prior
    tempered = channel**alpha @ prior
    with jax.enable_x64(True):
        returns = np.asarray(sibson_returns(jnp.log(predictive), jnp.log(tempered), alpha))
        eta = (alpha - 1) / alpha
        actual = np.log(predictive @ np.exp(eta * returns)) / eta
        exact = np.log(np.sum(tempered ** (1 / alpha))) / eta
        np.testing.assert_allclose(actual, exact, atol=1e-12)
        # An unweighted mean of returns is not the objective.
        assert abs(np.dot(predictive, returns) - exact) > 1e-4
        # Trajectory-only likelihood constants must cancel.
        constants = jnp.array([12.0, -7.0, 31.0, 9.0])
        shifted = sibson_returns(jnp.log(predictive) + constants, jnp.log(tempered) + alpha * constants, alpha)
        np.testing.assert_allclose(shifted, returns, atol=1e-12)


def test_numerical_quadratics_match_direct_normalizer_integrals():
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(3, 2, 2))
    quadratic = matrix @ matrix.transpose(0, 2, 1)
    linear = rng.normal(size=(3, 2))
    bank = rng.normal(size=(128, 2))
    alphas = (0.9, 0.85, 0.8)
    with jax.enable_x64(True):
        full, lower, ess = quadrature_returns(
            jnp.asarray(quadratic), jnp.asarray(linear), jnp.asarray(bank), alphas=alphas, prefix_size=32
        )
        for count, actual in [(128, full), (32, lower)]:
            scores = np.array([[b @ d - 0.5 * d @ A @ d for d in bank[:count]] for A, b in zip(quadratic, linear)])
            z = np.exp(scores).mean(axis=1)
            expected = np.stack(
                [(np.log(np.exp(a * scores).mean(axis=1)) - a * np.log(z)) / (a - 1) for a in alphas], axis=1
            )
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert np.all((np.asarray(ess) >= 1) & (np.asarray(ess) <= 128))


def test_gaussian_reference_matches_gauss_hermite_integration():
    points, weights = np.polynomial.hermite.hermgauss(100)
    alphas = (0.9, 0.85, 0.8)
    with jax.enable_x64(True):
        actual = gaussian_reference_returns(jnp.array([[[2.0]]]), jnp.array([[0.7]]), jnp.array([[0.4]]), alphas=alphas)
        delta = points * np.sqrt(0.8)
        likelihood = np.exp(0.7 * delta - delta**2)
        normalizers = [np.dot(weights, likelihood**a) / np.sqrt(np.pi) for a in (1.0, *alphas)]
        expected = [(np.log(normalizers[i + 1]) - a * np.log(normalizers[0])) / (a - 1) for i, a in enumerate(alphas)]
        np.testing.assert_allclose(actual[0], expected, atol=1e-12)


def test_objective_bootstrap_pools_banks_before_log_and_pairs_policies():
    alpha, eta = 0.85, (0.85 - 1) / 0.85
    values = np.array([[0.7, 0.8, 0.9], [0.4, 0.6, 0.8]])
    baseline = bootstrap_objectives(values, alpha, num_draws=1024, seed=4)
    improved = bootstrap_objectives(values * np.exp(eta * 0.2), alpha, num_draws=1024, seed=4)
    for mode in baseline:
        np.testing.assert_allclose(improved[mode] - baseline[mode], 0.2, atol=1e-14)
    with jax.enable_x64(True):
        path_returns = jnp.array([1.0, 2.0, 8.0])
        expected = np.log(np.exp(eta * np.asarray(path_returns)).mean()) / eta
        np.testing.assert_allclose(objective_from_returns(path_returns, alpha), expected, atol=1e-12)
        assert float(objective_from_returns(path_returns, alpha)) < float(path_returns.mean())


def test_ibis_replay_matches_exact_fixed_histories_without_resampling():
    class Prior:
        def sample(self, rng_key, sample_shape):
            assert sample_shape == (2,)
            return jnp.array([[0.0], [1.0]])

        def log_prob(self, theta):
            return jnp.full(theta.shape[:-1], -jnp.log(2.0))

    class Likelihood:
        param_dim = obs_dim = design_dim = 1

        def log_prob(self, next_observation, theta, observation, design):
            p = jnp.where(theta[0] == 0, 0.2 + 0.2 * design[0], 0.8 - 0.1 * design[0])
            return jnp.where(next_observation[0] == 1, jnp.log(p), jnp.log1p(-p))

    class NoMove:
        def apply(self, *, belief, **kwargs):
            return belief, jnp.array(0.0)

    dynamics = SMCBeliefDynamics(Prior(), Likelihood(), NoMove(), 0.0, num_particles=2)
    observations = jnp.array([[[0.0], [1.0], [0.0]], [[0.0], [0.0], [1.0]]])
    designs = jnp.array([[[0.0], [1.0]], [[0.0], [0.0]]])
    alpha = 0.85
    actual = jax.jit(lambda o, d: replay_ibis_returns(dynamics, o, d, jax.random.PRNGKey(17), alpha=alpha))(
        observations, designs
    )
    channel = np.array([[0.2 * 0.6, 0.8 * 0.3], [0.8 * 0.2, 0.2 * 0.8]])
    expected = (np.log(np.mean(channel**alpha, axis=1)) - alpha * np.log(np.mean(channel, axis=1))) / (alpha - 1)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
