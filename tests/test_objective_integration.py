"""Objective selection and entropy conventions through public execution paths."""

import importlib
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from distrax import Block
from flax import nnx

from robayesed.arch import RecurrentEncoder
from robayesed.arch import SetEncoder
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.bamdp._smc_core import smc_for_bamdp
from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.envs.priors import GaussianPrior
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_iso_proposal
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import GaussSetPolicy
from robayesed.policy import Tanh
from robayesed.policy import UniformPoolingPolicy
from robayesed.policy import UniformRecurrentPolicy
from robayesed.tokenizer import BeliefTokenizer


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.65])
def test_outer_smc_uses_rsac_entropy_inside_utility(alpha, objective):
    env = create_linear_kalman_bamdp().with_objective(objective)
    policy = GaussRecurrentPolicy(
        RecurrentEncoder(2, 1, (4,), (4,), rngs=nnx.Rngs(1)),
        GaussDecoder(4, (4,), 1, rngs=nnx.Rngs(2)),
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
    path_log_probs = policy.pathwise_log_prob(history.particles.observations, history.particles.designs)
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


@pytest.mark.parametrize("objective", ["sibson", "arimoto"])
@pytest.mark.parametrize("use_nominal", [False, True])
def test_belief_policy_callers_prepare_weights_from_dynamics(objective, use_nominal, monkeypatch):
    module = importlib.import_module("robayesed.bamdp.policy_gradient")
    smc_module = importlib.import_module("robayesed.bamdp._smc_core")
    env = create_linear_bamdp(
        create_random_walk_kernel(make_iso_proposal(0.1), num_moves=1), num_particles=16, ess_threshold=1.1
    ).with_objective(objective)
    prior = env.dynamics.prior
    assert isinstance(prior, GaussianPrior)
    tokenizer = BeliefTokenizer(env.param_dim, prior.mean, jnp.sqrt(jnp.diag(prior.cov)), use_nominal=use_nominal)
    policy = GaussSetPolicy(
        SetEncoder(tokenizer, 4, 1, 1, 3, rngs=nnx.Rngs(1)),
        GaussDecoder(3 + env.obs_dim, (4,), env.design_dim, rngs=nnx.Rngs(2)),
        Block(Tanh(), ndims=1),
    )
    alpha, beta = 0.4, 0.7

    def prepared_weights(belief):
        if not use_nominal:
            return {}
        correction = (1 - alpha) * belief.cumulative_loglik
        if objective == "arimoto":
            correction += (1 - alpha) * belief.log_prior
        return {"nominal_weights": jax.nn.softmax(belief.log_weights + correction, axis=-1)}

    if not use_nominal:

        def unexpected_recovery(*args, **kwargs):
            raise AssertionError("single-channel policies must not recover nominal weights")

        monkeypatch.setattr(module, "nominal_log_weights_from_alpha", unexpected_recovery)
        monkeypatch.setattr(smc_module, "nominal_log_weights_from_alpha", unexpected_recovery)

    original_smc = module.smc_for_bamdp
    original_train = module.train_gauss_set_policy
    updates = []

    def checked_smc(**kwargs):
        result = original_smc(**kwargs)
        history, beliefs, evidence, _, _ = result
        decisions = jax.tree.map(lambda x: x[:-1], beliefs)
        log_probs = policy.log_prob(
            history.particles.designs[1:],
            decisions,
            history.particles.observations[:-1],
            **prepared_weights(decisions),
        )
        utilities = jnp.sum(history.rewards[1:] - beta * log_probs, axis=0)
        expected = jax.nn.logsumexp(((alpha - 1) / alpha) * utilities) - jnp.log(2)
        np.testing.assert_allclose(evidence, expected, atol=3e-6)
        return result

    def checked_train(**kwargs):
        expected = prepared_weights(kwargs["beliefs"])
        if use_nominal:
            np.testing.assert_allclose(kwargs["nominal_weights"], expected["nominal_weights"], atol=1e-7)
        else:
            assert kwargs["nominal_weights"] is None
        loss, grad_norm = original_train(**kwargs)
        assert jnp.isfinite(loss) and jnp.isfinite(grad_norm) and grad_norm > 0
        updates.append(loss)
        return loss, grad_norm

    monkeypatch.setattr(module, "smc_for_bamdp", checked_smc)
    monkeypatch.setattr(module, "train_gauss_set_policy", checked_train)
    module.policy_gradient(
        jax.random.PRNGKey(9),
        policy,
        env.dynamics,
        env.reward_fn,
        alpha=alpha,
        slew_rate=0.0,
        entropy_mult=beta,
        num_time_steps=2,
        num_particles=2,
        ess_threshold=0.0,
        num_epochs=1,
        policy_batch_size=2,
    )
    assert len(updates) == 2


@pytest.mark.parametrize("backend", [_rsac_pooling, _rsac_recurrent])
@pytest.mark.parametrize("inference", ["kalman", "smc"])
def test_arimoto_rollout_initialization_and_updates_reach_rsac(backend, inference):
    if inference == "kalman":
        env = create_linear_kalman_bamdp()
    else:
        env = create_linear_bamdp(
            create_random_walk_kernel(make_iso_proposal(0.1), num_moves=1), num_particles=32, ess_threshold=1.1
        )
    env = env.with_objective("arimoto")
    policy_type = UniformPoolingPolicy if backend is _rsac_pooling else UniformRecurrentPolicy
    policy = policy_type(jnp.array([-1.0]), jnp.array([1.0]))
    alpha = 0.6
    rollout = backend.collect_rollout(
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


@pytest.mark.parametrize("alpha,beta", [(0.5, 0.2), (1.65, 0.2), (1.65, 3.0)])
def test_policy_gradient_m_step_matches_exact_entropy_regularized_score(alpha, beta, monkeypatch):
    module = importlib.import_module("robayesed.bamdp.policy_gradient")
    particles = SimpleNamespace(designs=jnp.zeros((2, 2, 1)), observations=jnp.zeros((2, 2, 1)))
    monkeypatch.setattr(module.nnx, "Optimizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "smc_for_bamdp", lambda **kwargs: (None,) * 5)
    monkeypatch.setattr(module, "backward_tracing", lambda **kwargs: (particles, None, None))
    captured = []

    class ReachedUpdate(Exception):
        pass

    def capture(**kwargs):
        captured.append(kwargs["sign"])
        raise ReachedUpdate

    monkeypatch.setattr(module, "train_gauss_recurrent_policy", capture)
    with pytest.raises(ReachedUpdate):
        module.policy_gradient(
            jax.random.PRNGKey(1),
            None,
            None,
            None,
            alpha=alpha,
            slew_rate=0,
            entropy_mult=beta,
            num_time_steps=1,
            num_particles=2,
            num_epochs=1,
            policy_batch_size=2,
        )
    eta = (alpha - 1) / alpha
    rewards = jnp.array([0.1, 1.3])
    logits = jnp.array([-0.3, 0.4])

    def exact_objective(x):
        log_pi = jax.nn.log_softmax(x)
        return jax.nn.logsumexp(log_pi + eta * (rewards - beta * log_pi)) / eta

    log_pi = jax.nn.log_softmax(logits)
    tilted = jax.nn.softmax(log_pi + eta * (rewards - beta * log_pi))
    m_step = jax.grad(lambda x: captured[0] * jnp.dot(tilted, jax.nn.log_softmax(x)))(logits)
    # The implementation omits only the fixed positive factor 1/abs(eta).
    np.testing.assert_allclose(m_step / abs(eta), jax.grad(exact_objective)(logits), atol=2e-6)
