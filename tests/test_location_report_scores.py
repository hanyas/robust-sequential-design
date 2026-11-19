"""Absolute normalized final scores, independently checked against Gaussian Bayes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from experiments.studies.location_calibration_bias.report_scores import (
    GaussianPriorReportScorer, normal_bank, normalizer_seed,
)
from robayesed.envs.priors import GaussianPrior
from tests.test_arimoto_inference import ScalarGaussianLikelihood


@pytest.mark.parametrize("objective,alpha", [("log", 1.), ("sibson", .2), ("sibson", .8), ("arimoto", .2), ("arimoto", .8)])
def test_absolute_final_scores_match_analytic_gaussian(objective, alpha):
    with jax.enable_x64(True):
        prior = GaussianPrior(jnp.array([.4]), jnp.array([[1.3]]))
        theta = np.array([[.2], [1.3], [-.4]])
        y = np.array([[1.2, -.3], [.1, .7], [-.2, .5]])
        x = np.array([[.5, 1.1], [.9, -.7], [-.1, .6]])
        obs = np.concatenate([np.zeros((3,1)), y], axis=1)[...,None]
        scorer = GaussianPriorReportScorer(ScalarGaussianLikelihood(), prior, parameter_batch_size=512, trajectory_batch_size=2)
        result = scorer.score(theta, obs, x[...,None], normal_bank(1,16,123), alpha=alpha, objective=objective, bank_powers=[14,16])
        beta = alpha if objective == "arimoto" else 1.
        variance = 1/(beta/1.3 + alpha*(x*x).sum(axis=1))
        mean = variance*(beta*.4/1.3 + alpha*(x*y).sum(axis=1))
        expected = -.5*np.log(2*np.pi*variance) - .5*(theta[:,0]-mean)**2/variance
        np.testing.assert_allclose(result["log_scores"][-1], expected, atol=3e-4, rtol=0)
        assert result["log_scores"].shape == (2,3)
        assert np.all(result["ess"] > 0)
        assert np.all(result["ess"] <= np.array([2**14,2**16])[:,None]*(1+1e-12))


@pytest.mark.parametrize("objective,alpha", [("log",1.),("sibson",.4),("arimoto",.4)])
def test_no_observations_returns_correct_normalized_prior_report(objective, alpha):
    with jax.enable_x64(True):
        prior = GaussianPrior(jnp.array([.4]), jnp.array([[1.3]]))
        theta = np.array([[.1], [2.]])
        scorer = GaussianPriorReportScorer(ScalarGaussianLikelihood(), prior, parameter_batch_size=16)
        r = scorer.score(theta,np.zeros((2,1,1)),np.zeros((2,0,1)),normal_bank(1,6,9),alpha=alpha,objective=objective,bank_powers=[4,6])
        variance = 1.3/(alpha if objective == "arimoto" else 1.)
        expected = -.5*np.log(2*np.pi*variance)-.5*(theta[:,0]-.4)**2/variance
        np.testing.assert_allclose(r["log_scores"],np.broadcast_to(expected,(2,2)),atol=1e-12)
        np.testing.assert_allclose(r["log_normalizers"],0,atol=1e-12)


def test_true_parameter_never_enters_normalizer_and_alpha_one_agrees():
    with jax.enable_x64(True):
        prior = GaussianPrior(jnp.zeros(1),jnp.eye(1))
        scorer = GaussianPriorReportScorer(ScalarGaussianLikelihood(),prior,parameter_batch_size=32)
        theta=np.array([[-2.],[3.]])
        observations=np.array([[[0.],[1.]],[[0.],[1.]]])
        designs=np.ones((2,1,1))
        bank=normal_bank(1,10,19)
        scores=[]
        for objective in ("log","sibson","arimoto"):
            r=scorer.score(theta,observations,designs,bank,alpha=1.,objective=objective,bank_powers=[10])
            np.testing.assert_array_equal(r["log_normalizers"][:,0],r["log_normalizers"][:,1])
            scores.append(r["log_scores"])
        np.testing.assert_array_equal(scores[0],scores[1])
        np.testing.assert_array_equal(scores[0],scores[2])


def test_normalizer_banks_are_nested_and_separate_across_replicates():
    seed=normalizer_seed(10007)
    np.testing.assert_array_equal(normal_bank(4,8,seed),normal_bank(4,10,seed)[:256])
    assert seed != normalizer_seed(10007,1) != normalizer_seed(10009)


@pytest.mark.parametrize("objective,alpha", [("log",1.),("sibson",.4),("arimoto",.4)])
def test_importance_quadrature_recovers_tail_posterior_normalization(objective, alpha):
    """The Gaussian target is analytic here; ordinary prior draws miss its peak."""
    with jax.enable_x64(True):
        prior=GaussianPrior(jnp.zeros(1),jnp.eye(1))
        scales=(1.,2.,4.)
        scorer=GaussianPriorReportScorer(ScalarGaussianLikelihood(),prior,
                                        parameter_batch_size=512,proposal_scales=scales)
        theta=np.array([[0.],[5.]])
        observations=np.broadcast_to(np.array([[[0.],[10.]]]),(2,2,1))
        designs=np.ones((2,1,1))
        bank=normal_bank(1,18,42,scales)
        np.testing.assert_array_equal(bank[:1024],normal_bank(1,10,42,scales))
        result=scorer.score(theta,observations,designs,bank,
                            alpha=alpha,objective=objective,bank_powers=[18])
        beta=alpha if objective=="arimoto" else 1.
        variance=1/(beta+alpha)
        mean=variance*alpha*10
        expected=-.5*np.log(2*np.pi*variance)-.5*(theta[:,0]-mean)**2/variance
        np.testing.assert_allclose(result["log_scores"][0],expected,atol=3e-4,rtol=0)


class SquaredParameterLikelihood(ScalarGaussianLikelihood):
    """Observing theta squared produces two separated posterior modes."""

    def log_prob(self, next_observations, theta, observations, design):
        return -.5*jnp.sum((next_observations-theta**2)**2)-.5*jnp.log(2*jnp.pi)


@pytest.mark.parametrize("objective,alpha", [("log",1.),("sibson",.4),("arimoto",.4)])
def test_nonlinear_bimodal_reports_match_independent_adaptive_quadrature(objective, alpha):
    with jax.enable_x64(True):
        prior=GaussianPrior(jnp.zeros(1),jnp.eye(1))
        scales=(1.,2.,4.)
        scorer=GaussianPriorReportScorer(SquaredParameterLikelihood(),prior,
                                        parameter_batch_size=512,proposal_scales=scales)
        theta=np.array([[-3.],[0.],[3.]])
        obs=np.broadcast_to(np.array([[[0.],[9.]]]),(3,2,1))
        result=scorer.score(theta,obs,np.ones((3,1,1)),normal_bank(1,18,47,scales),
                            alpha=alpha,objective=objective,bank_powers=[18])
        beta=alpha if objective=="arimoto" else 1.
        def log_target(t):
            return -.5*beta*t*t+.5*np.log(beta/(2*np.pi)) + alpha*(-.5*(9-t*t)**2-.5*np.log(2*np.pi))
        normalizer,error=quad(lambda t:np.exp(log_target(t)),-12,12,epsabs=1e-13,epsrel=1e-12)
        assert error<1e-10
        expected=log_target(theta[:,0])-np.log(normalizer)
        np.testing.assert_allclose(result["log_scores"][0],expected,atol=3e-4,rtol=0)
        assert result["log_scores"][0,0]>result["log_scores"][0,1]+10
        assert result["log_scores"][0,0]==result["log_scores"][0,2]
