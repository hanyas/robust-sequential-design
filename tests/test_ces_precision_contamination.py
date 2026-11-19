"""Sampling and scoring checks for CES precision misspecification."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logit
from scipy.stats import norm
from experiments.studies.ces_contamination.likelihoods import CESLikelihood
from experiments.studies.ces_contamination.study import model_settings
from robayesed.envs.models.elasticity import ElasticityLikelihood


def test_disabled_precision_changes_preserve_clean_model():
    with jax.enable_x64(True):
        theta=jnp.array([.5,.2,.3,.5,2.])
        design=jnp.array([.1,-.4,.7,-.1,-.2,.6])
        key=jax.random.PRNGKey(71)
        model=CESLikelihood()
        mu,sigma=ElasticityLikelihood()._eta_params(theta,design)
        noise_key,_,_=jax.random.split(key,3)
        expected=jnp.clip(jax.nn.sigmoid(mu+sigma*jax.random.normal(noise_key)),model.epsilon,1-model.epsilon)
        actual=model.sample(key,theta,jnp.zeros(1),design)
        np.testing.assert_array_equal(actual,jnp.atleast_1d(expected))
        np.testing.assert_array_equal(model.log_prob(actual,theta,jnp.zeros(1),design),ElasticityLikelihood().log_prob(actual,theta,jnp.zeros(1),design))
        canonical=model_settings({})
        assert not {'logit_noise_floor','basket_quantization','rating_num_levels'} & canonical.keys()


def test_noise_floor_and_executed_basket_quantities():
    with jax.enable_x64(True):
        theta=jnp.array([.5,.2,.3,.5,2.])
        base=ElasticityLikelihood()
        design=base._bijector().inverse(jnp.array([10.2,20.2,30.2,10.4,20.4,30.4]))
        mu,sigma=base._eta_params(theta,design)
        actual_mu,actual_sigma=CESLikelihood(logit_noise_floor=.5)._eta_params(theta,design)
        np.testing.assert_allclose(actual_mu,mu,atol=1e-12)
        np.testing.assert_allclose(actual_sigma**2,sigma**2+.25,atol=1e-12)
        rounded_mu,rounded_sigma=CESLikelihood(basket_quantization=1.)._eta_params(theta,design)
        np.testing.assert_allclose(rounded_mu,0.,atol=1e-12)
        np.testing.assert_allclose(rounded_sigma,.005*theta[-1],atol=1e-12)
        assert abs(float(mu))>.1


@pytest.mark.parametrize('levels',[2,5,11,21])
def test_rounded_rating_probabilities_match_normal_bins(levels):
    with jax.enable_x64(True):
        model=CESLikelihood(rating_num_levels=levels)
        values=np.asarray(model._rounded_rating(jnp.linspace(0,1,levels)))
        cutpoints=logit((np.arange(levels-1)+.5)/(levels-1))
        bounds=np.r_[-np.inf,cutpoints,np.inf]
        score=jax.jit(lambda y,mu,sigma:model._rounded_log_prob(y,mu,sigma))
        for mu in [-20.,-2.,0.,2.,20.]:
            for sigma in [.05,.5,2.,20.,1e6]:
                actual=np.exp(np.asarray(score(jnp.asarray(values),mu,sigma)))
                expected=np.diff(norm.cdf((bounds-mu)/sigma))
                np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=2e-7)
                np.testing.assert_allclose(actual.sum(),1.,atol=2e-10)
        assert np.isneginf(score(jnp.asarray(.123456),0.,1.))


def test_rounded_sampling_matches_mixture_bin_masses():
    with jax.enable_x64(True):
        model=CESLikelihood(logit_noise_floor=.75,logit_bias=1.5,rating_num_levels=11,contamination_prob=.25)
        theta=jnp.array([.5,1/3,1/3,1/3,2.]);design=jnp.zeros(6);obs=jnp.zeros(1)
        samples=np.asarray(jax.jit(lambda keys:model.sample(keys,theta,obs,design))(jax.random.split(jax.random.PRNGKey(319),50000)))[:,0]
        values=np.asarray(model._rounded_rating(jnp.linspace(0,1,11)))
        predicted=np.exp(np.asarray(model.log_prob(jnp.asarray(values[:,None]),theta,obs,design)))
        frequencies=np.asarray([(samples==value).mean() for value in values])
        assert np.all(np.isfinite(model.log_prob(jnp.asarray(samples[:,None]),theta,obs,design)))
        np.testing.assert_allclose(frequencies,predicted,atol=.01,rtol=0)
        np.testing.assert_allclose(predicted.sum(),1.,atol=1e-10)


def test_rounded_likelihood_has_finite_float32_gradients():
    with jax.enable_x64(False):
        model=CESLikelihood(rating_num_levels=11)
        theta=jnp.tile(jnp.array([.5,.2,.3,.5,1.]),(5,1)).at[:,-1].set(jnp.array([1e-7,1e-3,1.,1e4,1e8]))
        design=jnp.array([.1,-.4,.7,-.1,-.2,.6]);obs=jnp.zeros(1)
        samples=model.sample(jax.random.split(jax.random.PRNGKey(519),5),theta,obs,design)
        gradients=jax.jit(jax.vmap(jax.grad(lambda param,y:model.log_prob(y,param,obs,design)),in_axes=(0,0)))(theta,samples)
        assert np.all(np.isfinite(gradients)),gradients
        # A high-sensitivity contrast can give an extremely narrow interior bin.
        score=jax.jit(jax.grad(lambda param:model.log_prob(jnp.array([.5]),param,obs,design)))(theta[-1])
        assert np.all(np.isfinite(score)),score
