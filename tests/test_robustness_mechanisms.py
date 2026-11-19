"""Scientific regression checks for the contamination-sensitivity and design-selection figures."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from experiments.studies.robustness_mechanisms.contamination_sensitivity import model as contamination
from experiments.studies.robustness_mechanisms.design_selection import model as design
from experiments.studies.robustness_mechanisms.design_selection import plot as design_plot


@pytest.mark.parametrize("weight,mean,std", [(0.25, 0, 1), (0, 6, 5)])
def test_uncontaminated_reports_and_values_have_zero_displacement(weight, mean, std):
    theta = np.linspace(-54, 66, 24001)
    score, tv, error = contamination.evaluate(theta, weight, mean, std, [0.2, 0.5, 0.8])
    np.testing.assert_allclose(score, 0, atol=2e-12)
    np.testing.assert_allclose(tv, 0, atol=2e-12)
    assert error < 2e-12


def test_separated_contamination_matches_analytic_tv_and_bounded_values():
    theta = np.linspace(-54, 66, 240001)
    alphas = np.array([0.2, 0.5, 0.8])
    score, tv, _ = contamination.evaluate(theta, 0.25, 10, 1, alphas)
    np.testing.assert_allclose(tv[0], 0.25 * (2 * ndtr(5) - 1), atol=5e-8, rtol=0)
    assert np.all((1 - alphas) * score[1:] <= 0.25 + 1e-12)
    assert np.all(tv[1:] < tv[0])


def test_variance_score_matches_independent_adaptive_integration():
    theta = np.linspace(-54, 66, 24001)
    score, _, _ = contamination.evaluate(theta, 0.25, 6, 5, [0.2, 0.5, 0.8])

    def logs(x):
        return contamination.normal_logpdf(x), contamination.mixture_logpdf(x, 0.25, 6, 5)

    expected = quad(lambda x: np.exp(logs(x)[1]) * (logs(x)[1] - logs(x)[0]), -54, 66, epsabs=1e-11, epsrel=1e-11)[0]
    np.testing.assert_allclose(score[0], expected, rtol=0, atol=1e-10)


def test_fixed_design_model_reproduces_the_full_alpha_spectrum():
    prior, channels = design.build()
    np.testing.assert_allclose(prior, [0.375] * 2 + [0.03125] * 8, atol=1e-15)
    assert channels.shape == (10, 10, 11)
    values, error = design.evaluate()
    np.testing.assert_array_equal(
        values.argmax(axis=-1) + 1,
        [[6, 1, 10], [6, 1, 10], [6, 1, 10], [6, 1, 9], [6, 3, 9], [6, 3, 9], [6, 5, 7], [6, 5, 7], [6, 6, 6]],
    )
    assert error < 1e-12
    limit, _ = design.evaluate(alphas=[1.0])
    np.testing.assert_allclose(limit[0], np.broadcast_to(limit[0, 0], (3, 10)), atol=1e-13)


@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.8])
def test_uninformative_channels_have_zero_value(alpha):
    prior, _ = design.build()
    channel = np.tile([0.3, 0.7], (len(prior), 1))
    value, _ = design.information(prior, channel, alpha)
    np.testing.assert_allclose(value, 0, atol=1e-13)


def test_uniform_prior_removes_sibson_arimoto_difference():
    _, channels = design.build()
    prior = np.full(10, 0.1)
    for alpha in [0.2, 0.5, 0.8]:
        values, error = design.exact(prior, channels, alpha)
        np.testing.assert_allclose(values[1], values[2], atol=1e-13)
        assert error < 1e-12


PAPER_DESIGN_TABLE = """alpha,log,sibson,arimoto,sibson_display,arimoto_display
0.0,3,NaN,NaN,1,5
0.1,3,1,5,1,5
0.2,3,1,5,1,5
0.3,3,1,5,1,5
0.4,3,1,5,1,5
0.5,3,2,4,2,4
0.6,3,2,4,2,4
0.7,3,2,4,2,4
0.8,3,2,4,3,3
0.9,3,3,3,3,3
1.0,3,NaN,NaN,3,3
"""


def test_paper_design_table_reproduces_the_published_figure_data(tmp_path):
    assert design.PAPER_DESIGNS == [1, 4, 6, 8, 10]
    design_plot.calculate(tmp_path)
    assert (tmp_path / "design_selection.csv").read_text() == PAPER_DESIGN_TABLE
    fine = np.round(np.arange(0.1, 0.905, 0.01), 10)
    for criterion, expected in ((1, [(0.47, 0.48, 2), (0.80, 0.81, 3)]), (2, [(0.49, 0.50, 4), (0.80, 0.81, 3)])):
        _, switches = design.switch_points(design.paper_success(), criterion, fine)
        assert [new for _, new in switches] == [new for _, _, new in expected]
        assert all(low < alpha < high for (alpha, _), (low, high, _) in zip(switches, expected))
