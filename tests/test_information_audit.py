"""Terminal mixture integration and exact bank-resampled tail statistics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

from experiments.shared.statistics import crossed_bootstrap_means
from experiments.studies.linear_prior_contamination.audit_information import lower_tail_bank_resamples
from experiments.studies.linear_prior_contamination.audit_information import terminal_information
from experiments.studies.linear_prior_contamination.component_information import component_bootstrap
from robayesed.evaluation.mixture import information_gain_increments


@pytest.mark.parametrize("separation", [0.0, 0.6, 5.0])
def test_terminal_information_matches_marginal_quadrature(separation):
    weights = np.array([0.4, 0.6])
    means, variances = np.array([0.0, separation]), np.array([0.5, 1.7])
    x, y = np.array([0.8, -0.3, 1.1]), np.array([1.1, -0.6, 0.4])
    A, a = x @ x, x @ y
    post_variance = 1 / (1 / variances + A)
    post_mean = post_variance * (means / variances + a)
    component_z = 0.5 * (np.log(post_variance / variances) - means**2 / variances + post_mean**2 / post_variance)
    log_z = logsumexp(np.log(weights) + component_z)

    def integrand(theta):
        prior = np.sum(weights * norm.pdf(theta, means, np.sqrt(variances)))
        log_ratio = a * theta - 0.5 * A * theta**2 - log_z
        return prior * np.exp(log_ratio) * log_ratio

    expected, error = quad(integrand, -15, separation + 15, epsabs=1e-11)
    assert error < 1e-8
    actual = terminal_information(
        x[None, :, None],
        y[None],
        np.array([[0.3]]),
        log_weights=np.log(weights),
        means=means[:, None],
        covariances=variances[:, None, None],
    )
    np.testing.assert_allclose(actual["U"], expected, atol=1e-11)
    np.testing.assert_allclose(actual["log_z"], log_z, atol=1e-11)
    np.testing.assert_allclose(actual["i"], a * 0.3 - 0.5 * A * 0.3**2 - log_z, atol=1e-11)


def test_terminal_information_matches_existing_mixture_solver_for_complete_history():
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(3, 4, 2)), rng.normal(size=(3, 4))
    means = np.array([[0.3, -0.7], [0.1, 1.5]])
    covariances = np.array([[[0.8, 0.1], [0.1, 0.3]], [[1.7, -0.4], [-0.4, 0.6]]])
    weights = np.array([0.25, 0.75])
    actual = terminal_information(
        x, y, rng.normal(size=(3, 2)), log_weights=np.log(weights), means=means, covariances=covariances
    )

    class CompleteHistoryLikelihood:
        obs_dim, param_dim, design_dim = 4, 2, 8

        def statistics(self, observation, design):
            return design.reshape(4, 2), jnp.zeros(4), jnp.eye(4)

    with jax.enable_x64(True):
        reference = information_gain_increments(
            CompleteHistoryLikelihood(),
            jnp.asarray(np.stack((np.zeros_like(y), y), axis=1)),
            jnp.asarray(x.reshape(3, 1, 8)),
            log_weights=jnp.log(weights),
            means=jnp.asarray(means),
            covariances=jnp.asarray(covariances),
        )
    np.testing.assert_allclose(actual["U"], np.asarray(reference.total)[:, 0], atol=1e-11)
    reference_z = np.asarray(reference.log_predictive)[:, 0] + 2 * np.log(2 * np.pi) + 0.5 * np.sum(y**2, axis=1)
    np.testing.assert_allclose(actual["log_z"], reference_z, atol=1e-11)


def test_gaussian_mean_history_gain_equals_expected_information():
    points, weights = np.polynomial.hermite.hermgauss(30)
    variance, mean, design = 1.3, 0.2, 0.9
    ys = design * mean + np.sqrt(2 * (1 + design**2 * variance)) * points
    scores = terminal_information(
        np.full((len(ys), 1, 1), design),
        ys[:, None],
        np.full((len(ys), 1), mean),
        log_weights=np.zeros(1),
        means=np.array([[mean]]),
        covariances=np.array([[[variance]]]),
    )
    np.testing.assert_allclose(
        np.dot(weights, scores["U"]) / np.sqrt(np.pi), 0.5 * np.log1p(design**2 * variance), atol=1e-12
    )


def test_uninformative_history_has_zero_information_with_zero_weight_component():
    scores = terminal_information(
        np.zeros((2, 5, 1)),
        np.ones((2, 5)),
        np.zeros((2, 1)),
        log_weights=np.array([0.0, -np.inf]),
        means=np.array([[0.0], [2.0]]),
        covariances=np.array([[[1.0]], [[0.5]]]),
    )
    for value in scores.values():
        np.testing.assert_allclose(value, 0, atol=1e-12)


@pytest.mark.parametrize("fraction", [0.05, 0.2, 0.5, 1.0])
def test_prefix_tail_equals_explicit_bank_resampling(fraction):
    rng = np.random.default_rng(17)
    values = rng.integers(-10, 20, size=(4, 20)).astype(float)  # Include ties.
    indices = np.concatenate((rng.integers(4, size=(100, 4)), [[0, 0, 0, 0], [0, 1, 2, 3]]))
    counts = (indices[:, :, None] == np.arange(4)).sum(axis=1)
    actual = lower_tail_bank_resamples(values, counts, fraction=fraction)
    tail_count = int(fraction * values.size)
    expected = np.array([np.sort(values[banks], axis=None)[:tail_count].mean() for banks in indices])
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_resampling_plan_matches_existing_crossed_bootstrap():
    values = np.arange(25 * 10, dtype=float).reshape(25, 10) ** 1.5
    rng = np.random.default_rng(20260923)
    rows = rng.integers(25, size=(8192, 25))
    columns = rng.integers(10, size=(8192, 10))
    counts = (columns[:, :, None] == np.arange(10)).sum(axis=1)
    actor_draws = counts @ values.T / 10
    actual = actor_draws[np.arange(8192)[:, None], rows].mean(axis=1)
    expected = crossed_bootstrap_means(values, num_draws=8192, seed=20260923)["joint"]
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_component_bootstrap_recomputes_ratios_after_resampling_unequal_bank_counts():
    rng = np.random.default_rng(71)
    counts = np.array([[[1, 9], [8, 2], [3, 7]], [[6, 4], [9, 1], [2, 8]], [[4, 6], [1, 9], [7, 3]]])
    means = rng.normal(size=(2, 3, 3, 2, 2))
    sums = means * counts[None, ..., None]
    rows, columns = rng.integers(3, size=(50, 3)), rng.integers(3, size=(50, 3))
    actual = component_bootstrap(sums, counts, rows, columns)
    for kind in ("joint", "training", "evaluation"):
        expected = []
        for draw in range(50):
            actors = rows[draw] if kind != "evaluation" else np.arange(3)
            banks = columns[draw] if kind != "training" else np.arange(3)
            numerator = sums[:, actors][:, :, banks].sum(axis=2)
            denominator = counts[actors][:, banks].sum(axis=1)
            expected.append((numerator / denominator[None, ..., None]).mean(axis=1))
        np.testing.assert_allclose(actual[kind], expected, atol=1e-12)
    # Averaging per-bank conditional means would use the wrong weights.
    naive = means[:, rows[0]][:, :, columns[0]].mean(axis=(1, 2))
    assert not np.allclose(actual["joint"][0], naive)


def test_component_bootstrap_preserves_known_paired_effects():
    rng = np.random.default_rng(83)
    counts = rng.integers(1, 20, size=(4, 3, 2))
    sums = rng.normal(size=(2, 4, 3, 2, 2)) * counts[None, ..., None]
    effects = np.array([[0.01, 0.02], [0.7, 0.8]])
    sums[1] = sums[0] + counts[..., None] * effects
    result = component_bootstrap(sums, counts, rng.integers(4, size=(50, 4)), rng.integers(3, size=(50, 3)))
    for value in result.values():
        np.testing.assert_allclose(value[:, 1] - value[:, 0], np.broadcast_to(effects, (50, 2, 2)), atol=1e-12)
