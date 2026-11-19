"""Every likelihood's sample and log_prob agree, its density is normalized, and its gradients stay finite at the edges."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from jax.scipy.stats import norm

from experiments.studies.ces_contamination.likelihoods import CESLikelihood
from experiments.studies.location_bias.likelihoods import create_location_likelihood
from robayesed.envs import AffineDesignMap
from robayesed.envs import DesignMapped
from robayesed.envs import ElasticityLikelihood
from robayesed.envs import GaussianLikelihood
from robayesed.envs import create_cartpole_ssm
from robayesed.envs import create_htd_ssm
from robayesed.envs import create_kalman_bamdp
from robayesed.envs import create_linear_ssm
from robayesed.envs import create_location_ssm

NUM_SAMPLES = 20_000
EPSILON = 2.0**-22


def draw(likelihood, theta, obs, design, seed=0, num=NUM_SAMPLES):
    """Samples of the next observation, shape (num, obs_dim)."""
    return likelihood.sample(random.split(random.PRNGKey(seed), num), theta, obs, design)


def prior_draw(ssm, seed=3):
    """One parameter from the model's prior."""
    return ssm.prior.sample(random.PRNGKey(seed), (1,))[0]


def location_case(observation_bias=0.0):
    ssm = create_location_ssm()
    likelihood = create_location_likelihood(observation_bias=observation_bias)
    return likelihood, prior_draw(ssm), jnp.zeros(1), jnp.asarray([0.3, -0.2])


def linear_case():
    ssm = create_linear_ssm()
    return ssm.likelihood, prior_draw(ssm), jnp.asarray([0.3, -0.1]), jnp.asarray([0.5])


def cartpole_case():
    ssm = create_cartpole_ssm()
    return ssm.likelihood, prior_draw(ssm), jnp.asarray([0.1, 0.2, -0.1, 0.05]), jnp.asarray([0.4])


CONTINUOUS = {
    "location": location_case,
    "biased_location": lambda: location_case(observation_bias=-2.0),
    "linear": linear_case,
    "cartpole": cartpole_case,
}


@pytest.mark.parametrize("name", CONTINUOUS)
def test_continuous_samples_follow_the_normalized_density(name):
    likelihood, theta, obs, design = CONTINUOUS[name]()
    samples = np.asarray(draw(likelihood, theta, obs, design), dtype=np.float64)
    mean, std = samples.mean(axis=0), samples.std(axis=0)
    # Importance sampling from a Gaussian twice as wide as the samples: the weights integrate the density
    # to one, and their weighted mean recovers the sample mean only if sample and log_prob agree.
    scale = 2.0 * std
    z = random.normal(random.PRNGKey(1), (10 * NUM_SAMPLES, samples.shape[1]))
    proposals = jnp.asarray(mean) + jnp.asarray(scale) * z
    log_q = norm.logpdf(z).sum(axis=-1) - np.log(scale).sum()
    log_w = np.asarray(likelihood.log_prob(proposals, theta, obs, design), dtype=np.float64) - np.asarray(log_q)
    weights = np.exp(log_w)
    assert abs(weights.mean() - 1.0) < 0.02
    weighted_mean = (weights[:, None] * np.asarray(proposals, dtype=np.float64)).sum(axis=0) / weights.sum()
    assert np.all(np.abs(weighted_mean - mean) <= 6 * std / math.sqrt(NUM_SAMPLES) + 1e-6)


def test_htd_choices_are_binary_and_match_their_probabilities():
    ssm = create_htd_ssm(lapse_prob=0.02)
    likelihood, obs = ssm.likelihood, jnp.zeros(1)
    for seed, design in enumerate((jnp.asarray([0.2, -0.3]), jnp.asarray([-0.8, 0.9]))):
        theta = prior_draw(ssm, seed)
        samples = np.asarray(draw(likelihood, theta, obs, design, seed=seed))[:, 0]
        assert set(np.unique(samples)) <= {0.0, 1.0}
        p1 = float(jnp.exp(likelihood.log_prob(jnp.ones(1), theta, obs, design)))
        p0 = float(jnp.exp(likelihood.log_prob(jnp.zeros(1), theta, obs, design)))
        assert abs(p0 + p1 - 1.0) < 1e-5
        assert 0.02 - 1e-6 <= p1 <= 0.98 + 1e-6
        assert abs(samples.mean() - p1) <= 5 * math.sqrt(p1 * (1 - p1) / NUM_SAMPLES) + 1e-3
        assert likelihood.log_prob(jnp.asarray([0.5]), theta, obs, design) == -jnp.inf


def ces_inputs(u=50.0, swap=True):
    """Equal-utility baskets under equal weights, so the logit-rating mean is zero and its spread is moderate."""
    theta = jnp.asarray([0.5, 1 / 3, 1 / 3, 1 / 3, u])
    first = jnp.asarray([1.0, 2.0, 3.0])
    second = jnp.asarray([3.0, 1.0, 2.0]) if swap else jnp.asarray([90.0, 90.0, 90.0])
    design = (jnp.concatenate([first, second]) - 50.005) / 49.995
    return theta, jnp.zeros(1), design


def rounded_levels(levels):
    return np.asarray([max(EPSILON, min(i / (levels - 1), 1 - EPSILON)) for i in range(levels)], dtype=np.float32)


@pytest.mark.parametrize("levels", [2, 5])
def test_rounded_ces_ratings_take_their_level_probabilities(levels):
    likelihood = CESLikelihood(rating_num_levels=levels)
    theta, obs, design = ces_inputs()
    mu, sigma = likelihood.logit_params(theta, design)
    assert abs(float(mu)) < 1e-4 and 0.3 < float(sigma) < 3
    grid = rounded_levels(levels)
    probabilities = np.exp(np.asarray(likelihood.log_prob(jnp.asarray(grid)[:, None], theta, obs, design)))
    assert abs(probabilities.sum() - 1.0) < 1e-5
    samples = np.asarray(draw(likelihood, theta, obs, design))[:, 0]
    assert set(np.unique(samples)) <= set(grid.tolist())
    frequencies = np.array([(samples == level).mean() for level in grid])
    assert np.all(np.abs(frequencies - probabilities) <= 5 * np.sqrt(probabilities * (1 - probabilities) / NUM_SAMPLES) + 1e-3)
    assert likelihood.log_prob(jnp.asarray([0.37]), theta, obs, design) == -jnp.inf


@pytest.mark.parametrize("model", ["elasticity", "ces"])
@pytest.mark.parametrize("swap", [True, False])
def test_censored_ratings_integrate_to_one_and_match_samples(model, swap):
    likelihood = ElasticityLikelihood() if model == "elasticity" else CESLikelihood()
    theta, obs, design = ces_inputs(swap=swap)
    lower = float(jnp.exp(likelihood.log_prob(jnp.asarray([EPSILON]), theta, obs, design)))
    upper = float(jnp.exp(likelihood.log_prob(jnp.asarray([1 - EPSILON]), theta, obs, design)))
    # Integrate the interior density in logit space, where it is smooth.
    t = np.linspace(math.log(EPSILON / (1 - EPSILON)), -math.log(EPSILON / (1 - EPSILON)), 40_001)[1:-1]
    y = 1 / (1 + np.exp(-t))
    density = np.exp(np.asarray(likelihood.log_prob(jnp.asarray(y, dtype=jnp.float32)[:, None], theta, obs, design), dtype=np.float64))
    interior = np.trapezoid(density * y * (1 - y), t)
    assert abs(lower + upper + interior - 1.0) < 2e-3
    samples = np.asarray(draw(likelihood, theta, obs, design), dtype=np.float64)[:, 0]
    for mass, at in ((lower, samples <= EPSILON), (upper, samples >= 1 - EPSILON)):
        assert abs(at.mean() - mass) <= 5 * math.sqrt(max(mass * (1 - mass), 1e-12) / NUM_SAMPLES) + 1e-3
    for threshold in (0.25, 0.5, 0.75):
        below = t <= math.log(threshold / (1 - threshold))
        cdf = lower + np.trapezoid((density * y * (1 - y))[below], t[below])
        assert abs((samples <= threshold).mean() - cdf) <= 5 * math.sqrt(0.25 / NUM_SAMPLES) + 2e-3


def finite_gradient(likelihood, y, theta, obs, design):
    gradient = jax.grad(lambda th: likelihood.log_prob(jnp.asarray(y), th, obs, design))(theta)
    return bool(jnp.all(jnp.isfinite(gradient)))


@pytest.mark.parametrize("swap", [True, False])
def test_rating_gradients_stay_finite_at_the_censoring_bounds(swap):
    theta, obs, design = ces_inputs(swap=swap)
    for likelihood in (ElasticityLikelihood(), CESLikelihood()):
        for value in (EPSILON, 0.5, 1 - EPSILON):
            assert finite_gradient(likelihood, [value], theta, obs, design)
    rounded = CESLikelihood(rating_num_levels=2)
    for value in rounded_levels(2):
        assert finite_gradient(rounded, [value], theta, obs, design)


def test_choice_and_location_gradients_stay_finite_at_their_edges():
    htd = create_htd_ssm().likelihood
    for theta in (jnp.asarray([1e-6, 0.01]), jnp.asarray([5.0, 0.01])):
        for y in (0.0, 1.0):
            assert finite_gradient(htd, [y], theta, jnp.zeros(1), jnp.asarray([0.9, -0.9]))
    location = create_location_ssm().likelihood
    theta = jnp.asarray([0.4, -0.8, 1.0, 1.0])
    # A sensor placed exactly on a source: the distance smoothing keeps the gradient finite.
    on_source = theta[:2] / 4.0
    assert finite_gradient(location, [1.0], theta, jnp.zeros(1), on_source)


def test_design_maps_reach_their_bounds_and_wrap_the_model():
    bounds = AffineDesignMap(0.01, 100.0).forward(jnp.asarray([-1.0, 0.0, 1.0]))
    np.testing.assert_allclose(bounds, [0.01, 50.005, 100.0], rtol=0, atol=1e-5)
    ssm = create_location_ssm(design_bounds=(-2.0, 2.0))
    theta, obs, design, y = prior_draw(ssm), jnp.zeros(1), jnp.asarray([0.5, -1.0]), jnp.asarray([0.3])
    location = ssm.likelihood.physical_design(design)
    np.testing.assert_allclose(location, [1.0, -2.0])
    np.testing.assert_array_equal(
        ssm.likelihood.log_prob(y, theta, obs, design), ssm.likelihood.model.log_prob(y, theta, obs, location)
    )
    assert isinstance(ssm.likelihood, DesignMapped) and not isinstance(ssm.likelihood, GaussianLikelihood)
    with pytest.raises(TypeError):
        create_kalman_bamdp(ssm)
    linear = create_linear_ssm(design_bounds=(-3.0, 3.0)).likelihood
    assert isinstance(linear, GaussianLikelihood)
    observation = jnp.asarray([0.1, 0.2])
    for mapped, physical in zip(linear.statistics(observation, jnp.asarray([0.5])), linear.model.statistics(observation, jnp.asarray([1.5]))):
        np.testing.assert_array_equal(mapped, physical)


def test_htd_designs_map_to_positive_delays_and_smaller_immediate_rewards():
    ssm = create_htd_ssm()
    grid = jnp.linspace(-1.0, 1.0, 5)
    designs = jnp.stack(jnp.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    delays, rewards = ssm.likelihood.physical_design(designs).T
    assert jnp.all(delays > 0) and jnp.all((rewards > 0) & (rewards < 100))
    np.testing.assert_allclose(jnp.log(delays), 6 * designs[:, 0] - ssm.prior.log_k_mean, rtol=0, atol=1e-5)
