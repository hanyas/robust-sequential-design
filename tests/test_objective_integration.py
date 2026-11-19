"""Objective selection and entropy conventions through public execution paths."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from distrax import Block
from flax import nnx

from robayesed.arch import PoolingEncoder
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp._smc_core import smc_for_bamdp
from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.envs.priors import GaussianPrior
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_iso_proposal
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import Tanh
from robayesed.policy import UniformPoolingPolicy
from robayesed.tokenizer import PairTokenizer


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.65])
def test_outer_smc_uses_rsac_entropy_inside_utility(alpha, objective):
    env = create_linear_kalman_bamdp().with_objective(objective)
    policy = GaussPoolingPolicy(
        PoolingEncoder(PairTokenizer(2, 1), (4,), 4, rngs=nnx.Rngs(1)),
        GaussDecoder(7, (4,), 1, rngs=nnx.Rngs(2)),
        Block(Tanh(), ndims=1),
    )
    beta, slew = 0.3, 0.1
    history, beliefs, evidence, _, _ = smc_for_bamdp(
        jax.random.PRNGKey(9),
        policy,
        env.dynamics,
        env.reward_fn,
        alpha=alpha,
        slew_rate=slew,
        entropy_mult=beta,
        num_time_steps=3,
        num_particles=8,
        ess_threshold=0.0,
    )
    # No outer resampling (ess_threshold=0), so particle paths keep their indices.
    observations = history.particles.observations.swapaxes(0, 1)
    designs = history.particles.designs[1:].swapaxes(0, 1)
    num_time_steps = designs.shape[1]
    path_log_probs = sum(
        policy.log_prob(designs[:, t], observations, designs, jnp.arange(num_time_steps) < t)
        for t in range(num_time_steps)
    )
    changes = np.diff(np.asarray(history.particles.designs), axis=0)
    path_utilities = (np.asarray(history.rewards[1:]) - slew * (changes**2).sum(-1)).sum(0) - beta * path_log_probs
    eta = (alpha - 1) / alpha
    path_potentials = eta * path_utilities
    expected = jax.nn.logsumexp(jnp.asarray(path_potentials)) - np.log(8)
    np.testing.assert_allclose(evidence, expected, atol=2e-6)
    np.testing.assert_allclose(history.weights[-1], jax.nn.softmax(jnp.asarray(path_potentials)), atol=2e-6)
    power = alpha if objective == "arimoto" else 1.0
    prior = env.dynamics.prior
    assert isinstance(prior, GaussianPrior)
    np.testing.assert_allclose(beliefs.cov[0, 0], prior.cov / power, atol=2e-6)


@pytest.mark.parametrize("inference", ["kalman", "smc"])
def test_arimoto_rollout_initialization_and_updates_reach_rsac(inference):
    if inference == "kalman":
        env = create_linear_kalman_bamdp()
    else:
        env = create_linear_bamdp(
            create_random_walk_kernel(make_iso_proposal(0.1), num_moves=1), num_particles=32, ess_threshold=1.1
        )
    env = env.with_objective("arimoto")
    policy = UniformPoolingPolicy(jnp.array([-1.0]), jnp.array([1.0]))
    alpha = 0.6
    rollout = _rsac_pooling.collect_rollout(
        jax.random.PRNGKey(6), policy, env.dynamics, env.reward_fn, alpha=alpha, num_time_steps=2, num_sim_envs=3
    )
    assert jnp.all(jnp.isfinite(rollout.rewards))
    if inference == "kalman":
        prior = env.dynamics.prior
        assert isinstance(prior, GaussianPrior)
        np.testing.assert_allclose(rollout.beliefs.cov[0, 0], prior.cov / alpha, atol=2e-6)
    else:
        initial_lp = rollout.beliefs.log_prior[:, 0]
        expected = jax.nn.softmax((alpha - 1) * initial_lp, axis=-1)
        np.testing.assert_allclose(rollout.beliefs.weights[:, 0], expected, atol=2e-6)
        # Force resample/move so the selected objective also reaches the kernel.
        assert jnp.all(jnp.isfinite(rollout.beliefs.log_prior[:, -1]))
