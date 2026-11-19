"""Exact finite experiments check the paper objective without policy training."""

from itertools import product
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from robayesed.envs.rewards import kalman_expected_info_gain_increment
from robayesed.envs.rewards import robust_info_gain_increment
from robayesed.inference import nominal_log_weights_from_alpha
from robayesed.inference import update_smc_belief
from robayesed.inference.kalman import nominal_kalman_belief
from robayesed.inference.kalman import update_kalman_belief
from robayesed.numerics import exp_transform
from robayesed.numerics import soft_value
from robayesed.types import KalmanBelief
from robayesed.types import SMCBelief


class BinaryExperiment:
    # Two designs with different likelihoods under two possible parameters.
    obs_dim = param_dim = design_dim = 1
    probabilities = jnp.array([[0.1, 0.75], [0.6, 0.95]])

    def init(self, rng_key):
        return jnp.zeros(self.obs_dim)

    def sample(self, rng_key, theta, observations, design):
        p = self.probabilities[design[0].astype(int), theta[0].astype(int)]
        return jax.random.bernoulli(rng_key, p, shape=(self.obs_dim,)).astype(float)

    def log_prob(self, next_observations, theta, observations, design):
        p = self.probabilities[design[0].astype(int), theta[0].astype(int)]
        return jnp.where(next_observations[0] == 1, jnp.log(p), jnp.log1p(-p))


class GaussianExperiment(NamedTuple):
    matrix: Array
    covariance: Array
    design_dim: int = 1

    @property
    def obs_dim(self):
        return self.matrix.shape[0]

    @property
    def param_dim(self):
        return self.matrix.shape[1]

    def init(self, rng_key):
        return jnp.zeros(self.obs_dim)

    def sample(self, rng_key, theta, observations, design):
        return jax.random.multivariate_normal(rng_key, self.matrix @ theta, self.covariance)

    def log_prob(self, next_observations, theta, observations, design):
        return jnp.asarray(
            jax.scipy.stats.multivariate_normal.logpdf(next_observations, self.matrix @ theta, self.covariance)
        )

    def statistics(self, observation, design):
        return self.matrix, jnp.zeros(self.obs_dim), self.covariance


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.9, 1.0, 1.65])
def test_adaptive_two_step_objective_matches_exact_information(alpha, objective):
    """Compare sequential rewards to the joint distribution, not another rollout."""
    prior = np.array([0.3, 0.7])
    likelihood = BinaryExperiment()
    particles = jnp.arange(2, dtype=jnp.float32)[:, None]
    initial_weights = prior ** (alpha if objective == "arimoto" else 1.0)
    initial_weights /= initial_weights.sum()
    initial = SMCBelief(
        particles, jnp.log(initial_weights), jnp.asarray(initial_weights), jnp.arange(2), jnp.log(prior), jnp.zeros(2)
    )
    joint_columns, path_returns = [], []
    for outcomes in product((0, 1), repeat=2):
        belief = initial
        posterior = prior.copy()
        likelihood_product = np.ones(2)
        total = 0.0
        for t, outcome in enumerate(outcomes):
            # The second design depends on the first observation.
            design = jnp.array([0 if t == 0 else outcomes[0]])
            next_obs = jnp.array([outcome])
            log_likelihoods = jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))(
                next_obs, particles, jnp.zeros(1), design
            )
            gain, _ = robust_info_gain_increment(alpha, belief, log_likelihoods, objective=objective)
            total += float(gain)
            belief = update_smc_belief(alpha, likelihood, next_obs, belief, jnp.zeros(1), design)
            likelihood_product *= np.exp(np.asarray(log_likelihoods, dtype=np.float64))
            posterior = prior * likelihood_product
            posterior /= posterior.sum()
            _, recovered = nominal_log_weights_from_alpha(belief, alpha, objective=objective)
            np.testing.assert_allclose(recovered, posterior, rtol=2e-6)
        joint_columns.append(prior * likelihood_product)
        path_returns.append(total)
        if alpha != 1.0:
            if objective == "arimoto":
                renyi = (np.log(np.sum(prior**alpha)) - np.log(np.sum(posterior**alpha))) / (1 - alpha)
            else:
                renyi = np.log(np.sum(posterior**alpha * prior ** (1 - alpha))) / (alpha - 1)
            np.testing.assert_allclose(total, renyi, atol=3e-6)
    joint = np.asarray(joint_columns).T
    predictive = joint.sum(axis=0)
    if alpha == 1.0:
        expected = np.sum(joint * np.log(joint / (prior[:, None] * predictive[None])))
        actual = np.dot(predictive, path_returns)
    else:
        eta = (alpha - 1) / alpha
        # Sibson information directly from the complete adaptive channel.
        channel = joint / prior[:, None]
        if objective == "arimoto":
            expected = (
                np.log(np.sum(np.sum(joint**alpha, axis=0) ** (1 / alpha)) / np.sum(prior**alpha) ** (1 / alpha)) / eta
            )
        else:
            expected = np.log(np.sum(np.sum(prior[:, None] * channel**alpha, axis=0) ** (1 / alpha))) / eta
        actual = np.log(np.dot(predictive, np.exp(eta * np.asarray(path_returns)))) / eta
    np.testing.assert_allclose(actual, expected, atol=3e-6)


@pytest.mark.parametrize("alpha", [0.2, 0.7, 1.0])
def test_tempered_kalman_updates_match_batch_gaussian_conditioning(alpha):
    prior = SimpleNamespace(mean=np.array([0.2, -0.3]), cov=np.array([[1.2, 0.1], [0.1, 0.7]]))
    matrices = [np.array([[1.0, 0.4]]), np.array([[-0.3, 1.5]])]
    observations = [np.array([0.8]), np.array([-0.2])]
    covariance = np.array([[0.3]])
    belief = KalmanBelief(jnp.asarray(prior.mean), jnp.asarray(prior.cov))
    for H, y in zip(matrices, observations):
        likelihood = GaussianExperiment(jnp.asarray(H), jnp.asarray(covariance))
        belief = update_kalman_belief(alpha, belief, likelihood, jnp.asarray(y), jnp.zeros(1), jnp.zeros(1))
    H = np.vstack(matrices)
    y = np.concatenate(observations)
    # Direct conditioning of the joint Gaussian is an independent reference.
    for exponent, actual in ((alpha, belief), (1.0, nominal_kalman_belief(belief, prior, alpha))):
        innovation_cov = H @ prior.cov @ H.T + np.eye(2) * covariance[0, 0] / exponent
        gain = np.linalg.solve(innovation_cov, H @ prior.cov).T
        expected_mean = prior.mean + gain @ (y - H @ prior.mean)
        expected_cov = prior.cov - gain @ H @ prior.cov
        np.testing.assert_allclose(actual.mean, expected_mean, atol=2e-6)
        np.testing.assert_allclose(actual.cov, expected_cov, atol=2e-6)


def test_gaussian_information_gain_matches_parameter_entropy_reduction():
    H = np.array([[1.0, 0.2, -0.4], [0.5, -0.8, 0.3]])
    R = np.array([[0.3, 0.1], [0.1, 0.5]])
    P = np.array([[1.0, 0.2, 0.1], [0.2, 2.0, -0.1], [0.1, -0.1, 0.8]])
    posterior_cov = np.linalg.inv(np.linalg.inv(P) + H.T @ np.linalg.solve(R, H))
    expected = 0.5 * (np.linalg.slogdet(P)[1] - np.linalg.slogdet(posterior_cov)[1])
    likelihood = GaussianExperiment(jnp.asarray(H), jnp.asarray(R))
    actual = kalman_expected_info_gain_increment(
        likelihood, KalmanBelief(jnp.zeros(3), jnp.asarray(P)), jnp.zeros(2), jnp.zeros(1)
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-6)


@pytest.mark.parametrize("num_action_samples", [1, 2, 3])
def test_transformed_bellman_target_is_unbiased_under_inner_action_sampling(num_action_samples):
    eta = -0.5
    # Two equally likely observations, then two equally likely designs.
    rewards = np.array([0.2, 0.8])
    soft_q = np.array([[0.3, 1.2], [-0.2, 0.5]])
    exact_q = np.log(np.mean(np.exp(eta * rewards) * np.mean(np.exp(eta * soft_q), axis=1))) / eta
    targets = []
    for observation in (0, 1):
        for choices in product((0, 1), repeat=num_action_samples):
            v_hat = soft_value(jnp.asarray(soft_q[observation, list(choices)]), eta)
            targets.append(exp_transform(rewards[observation] + v_hat, eta))
    np.testing.assert_allclose(jnp.mean(jnp.stack(targets)), np.expm1(eta * exact_q) / eta, atol=2e-6)
