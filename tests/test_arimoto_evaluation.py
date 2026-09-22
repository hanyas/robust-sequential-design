"""Independent finite-prior and Gaussian references for Arimoto reports."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.envs.models.linear import GaussianPrior
from robayesed.evaluation import estimate_log_report_gains_from_trajectories
from robayesed.evaluation.linear_gaussian import log_report_gains
from tests.test_arimoto_inference import FinitePrior
from tests.test_arimoto_inference import ScalarGaussianLikelihood
from tests.test_paper_objective import BinaryExperiment


@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_arimoto_reports_match_exact_nonuniform_discrete_prior(batch_size):
    prior = FinitePrior()
    bank = prior.sample(jax.random.PRNGKey(0), (10,))
    true = jnp.array([[0.0], [1.0], [1.0]])
    observations = jnp.array([[[0.0], [1.0]], [[0.0], [1.0]], [[0.0], [0.0]]])
    designs = jnp.zeros((3, 1, 1))
    alphas = (0.3, 0.7, 1.0, 1.65)
    actual = estimate_log_report_gains_from_trajectories(
        BinaryExperiment(),
        true,
        observations,
        designs,
        bank,
        alphas=alphas,
        objective="arimoto",
        prior=prior,
        parameter_batch_size=batch_size,
        trajectory_batch_size=2,
    )
    posterior = np.array([[0.3, 0.7]]) * np.array([[0.1, 0.75], [0.1, 0.75], [0.9, 0.25]])
    posterior /= posterior.sum(-1, keepdims=True)
    expected = []
    for alpha in alphas:
        report = posterior**alpha
        report /= report.sum(-1, keepdims=True)
        indices = (np.arange(3), np.array([0, 1, 1]))
        expected.append(np.log(report[indices]) - np.log(posterior[indices]))
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_arimoto_report_estimator_requires_prior_density():
    with pytest.raises(ValueError, match="prior density"):
        estimate_log_report_gains_from_trajectories(
            BinaryExperiment(),
            jnp.zeros((1, 1)),
            jnp.zeros((1, 2, 1)),
            jnp.zeros((1, 1, 1)),
            jnp.zeros((1, 1)),
            alphas=(0.5,),
            objective="arimoto",
        )


def test_gaussian_arimoto_log_reports_match_powered_nominal_posterior():
    prior = GaussianPrior(jnp.array([0.4]), jnp.array([[1.3]]))
    likelihood = ScalarGaussianLikelihood()
    true = jnp.array([[0.2], [1.3]])
    observations = jnp.array([[[0.0], [1.2], [-0.3]], [[0.0], [0.1], [0.7]]])
    designs = jnp.array([[[0.5], [1.1]], [[0.9], [-0.7]]])
    alphas = np.array([0.3, 0.7, 1.0, 1.65])
    variance = 1 / (1 / 1.3 + np.sum(np.asarray(designs[..., 0]) ** 2, axis=1))
    mean = variance * (0.4 / 1.3 + np.sum(np.asarray(designs[..., 0] * observations[:, 1:, 0]), axis=1))
    standardized = (np.asarray(true[:, 0]) - mean) ** 2 / variance
    expected = 0.5 * np.log(alphas[:, None]) - 0.5 * (alphas[:, None] - 1) * standardized
    actual = log_report_gains(
        prior, likelihood, true, observations, designs, alphas=tuple(map(float, alphas)), objective="arimoto"
    )
    np.testing.assert_allclose(actual, expected, atol=2e-6)
