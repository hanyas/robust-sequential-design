"""Entropy annealing checks without running environment simulations or training."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from robayesed.bamdp import _rsac_core
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.bamdp import actor_critic
from robayesed.bamdp import cosine_entropy_schedule
from robayesed.bamdp import exponential_entropy_schedule
from robayesed.bamdp.schedules import entropy_schedule_value
from robayesed.critic import PoolingCriticEnsemble
from robayesed.critic import RecurrentCriticEnsemble
from robayesed.envs import create_linear_kalman_bamdp
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import GaussRecurrentPolicy


def test_exponential_schedule_decreases_without_holds_or_a_final_floor():
    schedule = exponential_entropy_schedule()
    np.testing.assert_allclose(
        np.asarray([schedule(epoch) for epoch in (0, 1250, 2500, 5000, 10000)]),
        [0.1, np.sqrt(0.001), 0.01, 0.001, 0.00001],
        rtol=1e-6,
    )
    values = np.asarray(jax.jit(jax.vmap(schedule))(jnp.arange(10001)))
    assert np.all(np.isfinite(values)) and np.all(values > 0)
    assert np.all(np.diff(values) < 0)
    # Extending training keeps the same multiplicative rate beyond the reference epoch.
    np.testing.assert_allclose(values[2500:5001] / values[:2501], 0.1, rtol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"init_value": 0},
        {"init_value": float("nan")},
        {"init_value": float("inf")},
        {"final_value": 0},
        {"final_value": -1},
        {"final_value": float("nan")},
        {"final_value": float("inf")},
        {"final_value": 0.1},
        {"final_value": 0.2},
        {"decay_epochs": 0},
        {"decay_epochs": -1},
        {"decay_epochs": True},
        {"decay_epochs": 1.5},
    ],
)
def test_exponential_schedule_rejects_nondecaying_or_invalid_parameters(options):
    with pytest.raises(ValueError):
        exponential_entropy_schedule(**options)


def test_cosine_schedule_holds_decays_and_finishes():
    schedule = cosine_entropy_schedule()
    np.testing.assert_allclose(
        np.asarray([schedule(epoch) for epoch in (0, 249, 250, 750, 1250, 2499)]),
        [0.1, 0.1, 0.1, 0.055, 0.01, 0.01],
        rtol=1e-6,
    )
    values = np.asarray(jax.jit(jax.vmap(schedule))(jnp.arange(2500)))
    assert np.all(np.diff(values) <= 0)
    immediate = cosine_entropy_schedule(init_value=0.2, final_value=0.01, hold_epochs=0, decay_epochs=1)
    np.testing.assert_allclose(np.asarray([immediate(0), immediate(1), immediate(100)]), [0.2, 0.01, 0.01], rtol=1e-6)


@pytest.mark.parametrize(
    "options",
    [
        {"init_value": 0},
        {"init_value": float("nan")},
        {"final_value": -1},
        {"final_value": float("inf")},
        {"hold_epochs": -1},
        {"hold_epochs": True},
        {"decay_epochs": 0},
        {"decay_epochs": 1.5},
    ],
)
def test_invalid_cosine_parameters_fail(options):
    with pytest.raises(ValueError):
        cosine_entropy_schedule(**options)


@pytest.mark.parametrize("value", [0.0, -0.1, float("nan"), float("inf"), [0.1, 0.2]])
def test_custom_schedule_rejects_bad_values_at_the_epoch_they_appear(value):
    schedule = lambda epoch: 0.1 if epoch < 4 else value
    assert float(entropy_schedule_value(schedule, 0)) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="epoch 4"):
        entropy_schedule_value(schedule, 4)


@pytest.mark.parametrize("learning_rate, decay", [(3e-4, 0), (0.0, 0), (None, 0.01)])
def test_schedule_cannot_compete_with_automatic_tuning(learning_rate, decay):
    with pytest.raises(ValueError, match="entropy_learning_rate=None"):
        _rsac_core.init_entropy_state(
            init_value=0.02,
            design_dim=2,
            learning_rate=learning_rate,
            entropy_schedule=cosine_entropy_schedule(),
            entropy_decay_rate=decay,
        )


def test_legacy_fixed_and_automatic_entropy_initialization():
    fixed = _rsac_core.init_entropy_state(init_value=0.02, design_dim=2, learning_rate=None)
    automatic = _rsac_core.init_entropy_state(init_value=0.03, design_dim=2, learning_rate=3e-4)
    assert fixed.optimizer is None
    assert automatic.optimizer is not None
    assert float(fixed.module.value) == pytest.approx(0.02)
    assert float(automatic.module.value) == pytest.approx(0.03)
    assert float(automatic.target) == -2


@pytest.mark.parametrize(
    "backend, policy_type, critic_type",
    [
        (_rsac_pooling, GaussPoolingPolicy, PoolingCriticEnsemble),
        (_rsac_recurrent, GaussRecurrentPolicy, RecurrentCriticEnsemble),
    ],
)
@pytest.mark.parametrize("scheduled", ["constant", "cosine", "exponential"])
def test_public_dispatch_and_epoch_schedule_reach_compiled_updates(
    monkeypatch,
    backend,
    policy_type,
    critic_type,
    scheduled,
):
    # Exercise the actual public dispatch and epoch loops; stub expensive SMC
    # and learning, retaining the real entropy state and a compiled reader.
    policy = policy_type(encoder=None, decoder=None, bijector=None)
    critics = critic_type(encoder=None, heads=None, num_heads=2)
    targets = critic_type(encoder=None, heads=None, num_heads=2)
    monkeypatch.setattr(backend, "init_policy_state", lambda **kw: SimpleNamespace(module=kw["policy"]))
    monkeypatch.setattr(backend, "init_critic_state", lambda **kw: SimpleNamespace(module=kw["critics"]))
    monkeypatch.setattr(backend, "init_proposal_state", lambda **kw: None)
    monkeypatch.setattr(backend, "make_warmup_policy", lambda *a: policy)
    monkeypatch.setattr(backend, "collect_rollout", lambda **kw: None)
    buffer = SimpleNamespace(
        init=lambda: None,
        ready=lambda *a: True,
        insert=lambda *a: None,
        sample_transitions=lambda *a: None,
        sample_windows=lambda *a: None,
    )
    monkeypatch.setattr(backend, "ReplayBuffer", lambda **kw: buffer)

    @nnx.jit
    def read_coefficient(module):
        return module.value

    seen = []
    reports = []
    evaluations = []

    def update(**kwargs):
        state = kwargs["entropy_state"]
        assert state.optimizer is None
        coefficient = read_coefficient(state.module)
        seen.append(float(coefficient))
        return {"entropy/value": coefficient}

    monkeypatch.setattr(backend, "training_step", update)
    schedule = {
        "constant": None,
        "cosine": cosine_entropy_schedule(hold_epochs=1, decay_epochs=2),
        "exponential": exponential_entropy_schedule(decay_epochs=2),
    }[scheduled]
    env = create_linear_kalman_bamdp()
    returned = actor_critic(
        jax.random.PRNGKey(0),
        policy,
        critics,
        targets,
        env.dynamics,
        env.reward_fn,
        alpha=0.5,
        entropy_init_mult=0.02,
        entropy_learning_rate=None,
        entropy_schedule=schedule,
        num_time_steps=2,
        num_sim_envs=1,
        max_buffer_size=2,
        min_buffer_size=1,
        num_learning_epochs=5,
        num_shared_updates=2,
        shared_batch_size=1,
        num_design_samples=1,
        metrics_callback=lambda epoch, values: reports.append((epoch, np.asarray(values["entropy/value"]))),
        evaluation_callback=evaluations.append,
    )
    expected = {
        "constant": [0.02] * 5,
        "cosine": [0.1, 0.1, 0.055, 0.01, 0.01],
        "exponential": [0.1, np.sqrt(0.001), 0.01, np.sqrt(0.00001), 0.001],
    }[scheduled]
    np.testing.assert_allclose(seen, np.repeat(expected, 2), rtol=1e-6)
    assert returned is policy
    assert evaluations == list(range(6))
    assert [epoch for epoch, values in reports] == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(
        np.stack([values for epoch, values in reports]), np.repeat(expected, 2).reshape(5, 2), rtol=1e-6
    )
