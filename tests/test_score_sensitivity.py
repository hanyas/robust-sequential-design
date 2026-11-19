"""Independent limits and integrals for the score-level contamination study."""

import numpy as np
import pytest

from experiments.studies.linear_prior_contamination.score_sensitivity import ALPHAS
from experiments.studies.linear_prior_contamination.score_sensitivity import adaptive_reference
from experiments.studies.linear_prior_contamination.score_sensitivity import gaussian_mixture_integrals
from experiments.studies.linear_prior_contamination.score_sensitivity import score_values


def test_identical_components_have_zero_divergence_and_score_change():
    result = score_values(gaussian_mixture_integrals(0, variance_ratio=1, shift_std=0.3, weight=0.25, order=128))
    for value in result.values():
        np.testing.assert_allclose(value, 0, atol=1e-13)


@pytest.mark.parametrize("distance", [0.5, 2.0])
def test_single_shifted_gaussian_matches_analytic_kl_and_renyi(distance):
    variance = 0.7
    actual = score_values(
        gaussian_mixture_integrals(distance, variance_ratio=1, shift_std=np.sqrt(variance), weight=1, order=128)
    )
    kl = distance**2 / (2 * variance)
    np.testing.assert_allclose(actual["kl"], kl, atol=1e-12)
    np.testing.assert_allclose(actual["renyi"], ALPHAS * kl, atol=1e-12)
    expected = -np.expm1(-(1 - ALPHAS) * kl)
    np.testing.assert_allclose(actual["normalized"], expected, atol=1e-12)


def test_wide_contaminant_at_zero_shift_matches_independent_adaptive_integral():
    geometry = dict(variance_ratio=40, shift_std=np.sqrt(0.1), weight=0.25)
    actual = score_values(gaussian_mixture_integrals(0, order=8192, **geometry))
    reference, _ = adaptive_reference(0, **geometry)
    for name, value in score_values(reference).items():
        np.testing.assert_allclose(actual[name], value, atol=1e-10, rtol=0)
    assert actual["kl"] > 4
    assert np.all(actual["normalized"] > 0.1)


def test_separated_components_obey_mixture_limit_and_log_score_asymptote():
    weight, ratio, distance, variance = 0.25, 40, 18, 0.1
    actual = score_values(
        gaussian_mixture_integrals(
            distance, variance_ratio=ratio, shift_std=np.sqrt(variance), weight=weight, order=256
        )
    )
    entropy = -weight * np.log(weight) - (1 - weight) * np.log1p(-weight)
    component_kl = 0.5 * (ratio - 1 - np.log(ratio) + distance**2 / variance)
    np.testing.assert_allclose(actual["kl"], weight * component_kl - entropy, atol=1e-10)
    np.testing.assert_allclose(actual["renyi"], -ALPHAS / (1 - ALPHAS) * np.log1p(-weight), atol=1e-12)
    np.testing.assert_allclose(actual["normalized"], weight, atol=1e-12)
    np.testing.assert_allclose(actual["score"], weight / (1 - ALPHAS), atol=1e-12)
