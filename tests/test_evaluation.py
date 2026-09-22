"""Evaluation identities checked against direct likelihood calculations."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from robayesed.envs import create_linear_ssm
from robayesed.evaluation import linear_gaussian
from robayesed.evaluation import path_log_likelihoods
from robayesed.evaluation import regret_gap_fraction
from robayesed.evaluation import spce_from_log_likelihoods


def _paths() -> tuple[jnp.ndarray, jnp.ndarray]:
    observations = jnp.asarray(
        [
            [[0.0, 0.0], [0.01, 0.3], [0.03, -0.1]],
            [[0.0, 0.0], [-0.02, -0.2], [-0.01, 0.15]],
        ]
    )
    designs = jnp.asarray([[[0.2], [-0.3]], [[0.1], [0.4]]])
    return observations, designs


def test_quadratic_statistics_reproduce_path_likelihood_differences() -> None:
    model = create_linear_ssm(prior_mean=jnp.asarray([14.7, 0.0, 3.0]), prior_std=0.3)
    observations, designs = _paths()
    reference = jnp.asarray([14.7, 0.0, 3.0])
    candidates = jnp.asarray(
        [
            [[14.7, 0.0, 3.0], [14.8, -0.2, 3.4]],
            [[14.6, 0.1, 2.8], [14.7, -1.0, 6.5]],
        ]
    )
    quadratic, linear = linear_gaussian.path_quadratic_statistics(
        model.likelihood,
        observations,
        designs,
        reference,
    )
    delta = candidates - reference
    quadratic_scores = jnp.einsum("np,nkp->nk", linear, delta) - 0.5 * jnp.einsum(
        "nkp,npq,nkq->nk",
        delta,
        quadratic,
        delta,
    )
    direct_scores = path_log_likelihoods(
        model.likelihood,
        observations,
        designs,
        candidates,
    )
    np.testing.assert_allclose(
        quadratic_scores[:, 1] - quadratic_scores[:, 0],
        direct_scores[:, 1] - direct_scores[:, 0],
        rtol=0.0,
        atol=5e-3,
    )


def test_gaussian_spce_uses_true_parameter_in_corrected_denominator() -> None:
    model = create_linear_ssm(prior_mean=jnp.asarray([14.7, 0.0, 3.0]), prior_std=0.3)
    observations, designs = _paths()
    true_parameters = jnp.asarray([[14.7, 0.0, 3.0], [14.6, 0.1, 2.8]])
    contrasts = jnp.asarray([[14.8, -0.2, 3.4], [14.7, -1.0, 6.5]])
    actual = linear_gaussian.estimate_pointwise_spce(
        model.likelihood,
        true_parameters,
        observations,
        designs,
        contrasts,
        reference_parameter=model.prior.mean,
        trajectory_batch_size=1,
    )
    candidates = jnp.concatenate(
        [
            true_parameters[:, None],
            jnp.broadcast_to(contrasts, (true_parameters.shape[0], *contrasts.shape)),
        ],
        axis=1,
    )
    log_likelihoods = path_log_likelihoods(
        model.likelihood,
        observations,
        designs,
        candidates,
    )
    expected = spce_from_log_likelihoods(log_likelihoods)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=5e-3)
    assert jnp.all(actual <= jnp.log(candidates.shape[1]) + 1e-6)


def test_log_report_gains_use_an_untempered_prior_and_alpha_one_baseline() -> None:
    model = create_linear_ssm(prior_mean=jnp.asarray([14.7, 0.0, 3.0]), prior_std=0.3)
    observations, designs = _paths()
    true_parameters = jnp.asarray([[14.7, 0.0, 3.0], [14.6, 0.1, 2.8]])
    gains = linear_gaussian.log_report_gains(
        model.prior,
        model.likelihood,
        true_parameters,
        observations,
        designs,
        alphas=(1.0, 0.8),
    )
    np.testing.assert_array_equal(gains[0], jnp.zeros(2))

    ordinary = linear_gaussian.terminal_belief(
        model.prior,
        model.likelihood,
        observations,
        designs,
        alpha=1.0,
    )
    tilted = linear_gaussian.terminal_belief(
        model.prior,
        model.likelihood,
        observations,
        designs,
        alpha=0.8,
    )
    expected_gain = linear_gaussian.gaussian_log_probability(
        true_parameters,
        tilted,
    ) - linear_gaussian.gaussian_log_probability(
        true_parameters,
        ordinary,
    )
    np.testing.assert_allclose(gains[1], expected_gain, rtol=1e-6, atol=1e-6)

    matrices, _, covariances = model.likelihood.statistics(observations[0, 0], designs[0, 0])
    first_step_fisher = matrices.T @ jnp.linalg.solve(covariances, matrices)
    prior_precision = jnp.linalg.inv(model.prior.cov)
    expected_first_step_covariance = jnp.linalg.inv(prior_precision + 0.8 * first_step_fisher)
    one_step = linear_gaussian.terminal_belief(
        model.prior,
        model.likelihood,
        observations[:1, :2],
        designs[:1, :1],
        alpha=0.8,
    )
    np.testing.assert_allclose(one_step.cov[0], expected_first_step_covariance, rtol=1e-6, atol=1e-6)


def test_regret_gap_fraction_is_ratio_of_means() -> None:
    nominal = jnp.asarray([1.0, 3.0])
    policy = jnp.asarray([2.0, 4.0])
    oracle = jnp.asarray([3.0, 7.0])
    actual = regret_gap_fraction(policy, nominal, oracle)
    assert np.isclose(float(actual), 1.0 / 3.0)
    assert not np.isclose(float(actual), np.mean([0.5, 0.25]))
    assert np.isnan(float(regret_gap_fraction(policy, nominal, nominal)))
    assert np.isnan(float(regret_gap_fraction(policy, oracle, nominal)))
