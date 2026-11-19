"""Uncertainty for trained policies evaluated on shared simulation banks."""

import numpy as np
import pytest

from experiments.shared.statistics import crossed_bootstrap_means


def test_evaluation_replication_does_not_hide_training_variation():
    values = np.broadcast_to(np.arange(10.0)[:, None], (10, 100))
    draws = crossed_bootstrap_means(values, num_draws=1024, seed=23)
    np.testing.assert_allclose(draws["evaluation"], values.mean())
    np.testing.assert_allclose(draws["joint"], draws["training"])
    assert np.std(draws["training"]) > 0.5


def test_shared_evaluation_noise_is_not_counted_as_independent_policy_noise():
    values = np.broadcast_to(np.arange(10.0)[None, :], (100, 10))
    draws = crossed_bootstrap_means(values, num_draws=1024, seed=23)
    np.testing.assert_allclose(draws["training"], values.mean())
    np.testing.assert_allclose(draws["joint"], draws["evaluation"])
    assert np.std(draws["evaluation"]) > 0.5


def test_paired_comparisons_preserve_shared_noise_and_constant_effects():
    baseline = np.random.default_rng(29).normal(size=(9, 10))
    reference = crossed_bootstrap_means(baseline, num_draws=257, seed=23)
    policy = crossed_bootstrap_means(baseline + 0.25, num_draws=257, seed=23)
    differences = crossed_bootstrap_means(np.full((9, 10), 0.25), num_draws=257, seed=23)
    for axis in reference:
        np.testing.assert_allclose(policy[axis] - reference[axis], differences[axis])


def test_joint_draws_match_the_existing_campaign_bootstrap():
    values = np.random.default_rng(29).normal(size=(10, 10))
    rng = np.random.default_rng(20260923)
    rows = rng.integers(10, size=(257, 10))
    columns = rng.integers(10, size=(257, 10))
    expected = values[rows[:, :, None], columns[:, None, :]].mean(axis=(1, 2))
    actual = crossed_bootstrap_means(values, num_draws=257, seed=20260923)
    np.testing.assert_array_equal(actual["joint"], expected)


@pytest.mark.parametrize("values", [np.ones(10), np.ones((1, 10)), np.ones((10, 1)), np.full((2, 2), np.nan)])
def test_crossed_bootstrap_rejects_unidentifiable_or_nonfinite_inputs(values):
    with pytest.raises(ValueError, match="finite matrix"):
        crossed_bootstrap_means(values, num_draws=10, seed=23)
