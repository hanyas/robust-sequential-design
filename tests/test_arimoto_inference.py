"""Arimoto prior tempering, nominal recovery, and moves against exact targets."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.envs.models.cartpole import LogNormalPrior
from robayesed.envs.models.linear import GaussianPrior
from robayesed.envs.rewards import kalman_robust_info_gain_increment
from robayesed.inference import create_independent_kernel
from robayesed.inference import create_learned_independent_kernel
from robayesed.inference import create_learned_random_walk_kernel
from robayesed.inference import create_log_independent_kernel
from robayesed.inference import create_log_random_walk_kernel
from robayesed.inference import create_mala_kernel
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import initialize_kalman_belief
from robayesed.inference import initialize_smc_belief
from robayesed.inference import make_iso_proposal
from robayesed.inference import nominal_log_weights_from_alpha
from robayesed.inference import update_kalman_belief
from robayesed.inference import update_smc_belief
from robayesed.inference.kalman import nominal_kalman_belief
from robayesed.types import SMCBelief
from tests.test_learned_proposal import _make_proposal


class FinitePrior:
    """An exact prior bank: three copies of state zero and seven of state one."""

    def sample(self, rng_key, sample_shape):
        assert sample_shape == (10,)
        return jnp.repeat(jnp.arange(2, dtype=float), jnp.array([3, 7]))[:, None]

    def log_prob(self, theta):
        return jnp.log(jnp.where(theta[..., 0] == 0, 0.3, 0.7))


class ScalarGaussianLikelihood(NamedTuple):
    obs_dim: int = 1
    design_dim: int = 1
    param_dim: int = 1

    def init(self, rng_key):
        return jnp.zeros(self.obs_dim)

    def sample(self, rng_key, theta, observations, design):
        return theta * design + jax.random.normal(rng_key, (self.obs_dim,))

    def log_prob(self, next_observations, theta, observations, design):
        return -0.5 * jnp.sum((next_observations - theta * design) ** 2) - 0.5 * jnp.log(2 * jnp.pi)

    def statistics(self, observation, design):
        return design.reshape(1, 1), jnp.zeros(1), jnp.eye(1)


@pytest.mark.parametrize("alpha", [0.3, 0.7, 1.65])
def test_arimoto_particle_initialization_tempers_prior_and_recovers_nominal(alpha):
    prior = FinitePrior()
    belief = initialize_smc_belief(jax.random.PRNGKey(0), prior, 10, alpha=alpha, objective="arimoto")
    mass = jnp.array([belief.weights[:3].sum(), belief.weights[3:].sum()])
    expected = np.array([0.3, 0.7]) ** alpha
    np.testing.assert_allclose(mass, expected / expected.sum(), rtol=2e-6)
    _, nominal = nominal_log_weights_from_alpha(belief, alpha, objective="arimoto")
    np.testing.assert_allclose(nominal, np.full(10, 0.1), atol=1e-7)
    np.testing.assert_allclose(belief.log_prior, prior.log_prob(belief.particles), atol=1e-7)


@pytest.mark.parametrize("alpha", [0.3, 0.7, 1.0, 1.65])
def test_arimoto_gaussian_updates_and_rewards_match_posterior_entropy(alpha):
    prior = GaussianPrior(jnp.array([0.4]), jnp.array([[1.3]]))
    likelihood = ScalarGaussianLikelihood()
    belief = initialize_kalman_belief(prior, alpha=alpha, objective="arimoto")
    np.testing.assert_allclose(belief.cov, prior.cov / alpha, rtol=2e-6)
    precision, information = 1 / 1.3, 0.4 / 1.3
    for y, design in [(1.8, 0.7), (-0.5, 1.2)]:
        next_precision = precision + design**2
        information += design * y
        obs, action = jnp.zeros(1), jnp.array([design])
        gain = kalman_robust_info_gain_increment(
            alpha, likelihood, prior, belief, jnp.array([y]), obs, action, objective="arimoto"
        )
        np.testing.assert_allclose(gain, 0.5 * np.log(next_precision / precision), atol=2e-6)
        belief = update_kalman_belief(alpha, belief, likelihood, jnp.array([y]), obs, action)
        nominal = nominal_kalman_belief(belief, prior, alpha, objective="arimoto")
        np.testing.assert_allclose(belief.mean, [information / next_precision], atol=2e-6)
        np.testing.assert_allclose(belief.cov, [[1 / (alpha * next_precision)]], rtol=2e-6)
        np.testing.assert_allclose(nominal.mean, belief.mean, atol=2e-6)
        np.testing.assert_allclose(nominal.cov, [[1 / next_precision]], rtol=2e-6)
        precision = next_precision


def make_belief(particles, prior, log_likelihood):
    n = len(particles)
    return SMCBelief(
        particles,
        jnp.full(n, -jnp.log(n)),
        jnp.full(n, 1 / n),
        jnp.arange(n),
        prior.log_prob(particles),
        log_likelihood,
    )


@pytest.mark.parametrize("kind", ["random_walk", "independent", "mala", "learned_random_walk", "learned_independent"])
def test_all_real_space_kernels_preserve_arimoto_gaussian_posterior(kind):
    alpha, y, n = 0.4, 2.0, 8192
    prior = GaussianPrior(jnp.array([-0.5]), jnp.array([[0.7]]))
    likelihood = ScalarGaussianLikelihood()
    variance = 1 / (alpha * (1 / 0.7 + 1))
    mean = (-0.5 / 0.7 + y) / (1 / 0.7 + 1)
    particles = mean + jnp.sqrt(variance) * jax.random.normal(jax.random.PRNGKey(12), (n, 1))
    log_likelihood = lambda x: jax.vmap(
        lambda theta: likelihood.log_prob(jnp.array([y]), theta, jnp.zeros(1), jnp.ones(1))
    )(x)
    belief = make_belief(particles, prior, log_likelihood(particles))
    if kind == "random_walk":
        kernel = create_random_walk_kernel(make_iso_proposal(0.8), num_moves=5)
    elif kind == "independent":
        kernel = create_independent_kernel(scale=1.2, num_moves=5)
    elif kind == "mala":
        kernel = create_mala_kernel(step_size=0.9, num_moves=5)
    else:
        random_walk = kind == "learned_random_walk"
        proposal = _make_proposal(likelihood, prior, step_model=random_walk)
        # Keep a modest nonzero mean so the learned random walk exercises
        # its asymmetric Hastings correction with appreciable acceptance.
        if random_walk:
            proposal.head.head_mean.kernel[...] *= 0.1
            proposal.head.head_log_std.kernel[...] = 0.0
            bias = proposal.head.head_log_std.bias
            assert bias is not None
            bias[...] = 0.0
        factory = create_learned_random_walk_kernel if random_walk else create_learned_independent_kernel
        kernel = factory(proposal, num_moves=5)
    moved, acceptance = kernel.apply(
        jax.random.PRNGKey(42),
        alpha,
        prior,
        likelihood,
        belief,
        jnp.array([[0.0], [y], [jnp.nan]]),
        jnp.ones((2, 1)),
        1,
        objective="arimoto",
    )
    assert 0.1 < float(acceptance) <= 1.0
    np.testing.assert_allclose(moved.particles.mean(), mean, atol=0.045)
    np.testing.assert_allclose(moved.particles.var(), variance, atol=0.06)
    np.testing.assert_allclose(moved.log_prior, prior.log_prob(moved.particles), atol=2e-6)
    np.testing.assert_allclose(moved.cumulative_loglik, log_likelihood(moved.particles), atol=2e-6)


@pytest.mark.parametrize("kind", ["random_walk", "independent"])
def test_log_space_kernels_temper_the_prior_but_not_the_coordinate_jacobian(kind):
    alpha, loc, scale, n = 0.4, -0.2, 0.6, 8192
    prior = LogNormalPrior(jnp.array([loc]), jnp.array([[scale**2]]))
    # p(theta)^alpha dtheta gives this Gaussian in z=log(theta).
    expected_mean = loc + (1 - alpha) * scale**2 / alpha
    expected_var = scale**2 / alpha
    z = expected_mean + jnp.sqrt(expected_var) * jax.random.normal(jax.random.PRNGKey(7), (n, 1))
    belief = make_belief(jnp.exp(z), prior, jnp.zeros(n))
    kernel = (
        create_log_random_walk_kernel(make_iso_proposal(0.8), num_moves=5)
        if kind == "random_walk"
        else create_log_independent_kernel(scale=1.2, num_moves=5)
    )
    moved, acceptance = kernel.apply(
        jax.random.PRNGKey(8),
        alpha,
        prior,
        ScalarGaussianLikelihood(),
        belief,
        jnp.zeros((2, 1)),
        jnp.ones((1, 1)),
        0,
        objective="arimoto",
    )
    assert float(acceptance) > 0.2
    np.testing.assert_allclose(jnp.log(moved.particles).mean(), expected_mean, atol=0.04)
    np.testing.assert_allclose(jnp.log(moved.particles).var(), expected_var, atol=0.04)
    np.testing.assert_allclose(moved.log_prior, prior.log_prob(moved.particles), atol=2e-6)


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
@pytest.mark.parametrize("use_nominal", [False, True])
def test_belief_networks_consume_prepared_weights(objective, use_nominal):
    from distrax import Block
    from flax import nnx

    from robayesed.arch import MLP
    from robayesed.arch import SetEncoder
    from robayesed.critic.belief import create_set_critic_ensemble
    from robayesed.critic.head import CriticHead
    from robayesed.policy import GaussDecoder
    from robayesed.policy import GaussSetPolicy
    from robayesed.policy import Tanh
    from robayesed.tokenizer import BeliefTokenizer

    alpha = 0.5
    belief = initialize_smc_belief(jax.random.PRNGKey(0), FinitePrior(), 10, alpha=alpha, objective=objective)
    belief = update_smc_belief(alpha, ScalarGaussianLikelihood(), jnp.array([1.5]), belief, jnp.zeros(1), jnp.ones(1))
    encoder = SetEncoder(
        BeliefTokenizer(1, jnp.zeros(1), jnp.ones(1), use_nominal=use_nominal), 4, 1, 1, 3, rngs=nnx.Rngs(1)
    )
    policy = GaussSetPolicy(encoder, GaussDecoder(4, (4,), 1, rngs=nnx.Rngs(2)), Block(Tanh(), ndims=1))
    critic = create_set_critic_ensemble(
        lambda rngs: nnx.clone(encoder),
        lambda rngs: CriticHead(MLP(5, (4,), 1, rngs=rngs)),
        num_heads=2,
        rngs=nnx.Rngs(3),
    )
    kwargs = {}
    nominal = None
    if use_nominal:
        _, nominal = nominal_log_weights_from_alpha(belief, alpha, objective)
        # The particles were sampled from the ordinary prior, so their nominal
        # importance weights are proportional to the ordinary likelihood.
        expected_nominal = jax.nn.softmax(-0.5 * (1.5 - belief.particles[:, 0]) ** 2)
        np.testing.assert_allclose(nominal, expected_nominal, atol=1e-7)
        kwargs["nominal_weights"] = nominal
        for network in (policy, critic):
            with pytest.raises(ValueError, match="nominal_weights is required"):
                network.encode(belief, jnp.zeros(1))
    expected = jnp.concatenate([encoder(belief.particles, belief.weights, nominal), jnp.zeros(1)])
    for network in (policy, critic):
        np.testing.assert_allclose(network.encode(belief, jnp.zeros(1), **kwargs), expected, atol=1e-6)
    assert critic.evaluate(expected, jnp.zeros(1)).shape == (2,)

    key = jax.random.PRNGKey(4)
    _, design, log_prob, mean = policy.sample_and_log_prob(key, belief, jnp.zeros(1), **kwargs)
    np.testing.assert_allclose(policy.log_prob(design, belief, jnp.zeros(1), **kwargs), log_prob, atol=2e-6)
    np.testing.assert_allclose(policy.mean(belief, jnp.zeros(1), **kwargs), mean, atol=1e-6)
    _, sampled, sampled_mean = policy.sample(key, belief, jnp.zeros(1), **kwargs)
    np.testing.assert_allclose(sampled, design, atol=1e-6)
    np.testing.assert_allclose(sampled_mean, mean, atol=1e-6)
