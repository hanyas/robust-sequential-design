"""Optional actor-update timing checks without simulated policy training."""

from types import SimpleNamespace
from typing import TypedDict
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.bamdp import actor_critic
from robayesed.bamdp.schedules import validate_update_schedule
from robayesed.critic import PoolingCriticEnsemble
from robayesed.critic import RecurrentCriticEnsemble
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import GaussRecurrentPolicy
from robayesed.types import BeliefDynamics


class UpdateTiming(TypedDict, total=False):
    num_critic_warmup_epochs: int
    policy_update_interval: int


@pytest.mark.parametrize(
    "backend, policy_type, critic_type",
    [
        (_rsac_pooling, GaussPoolingPolicy, PoolingCriticEnsemble),
        (_rsac_recurrent, GaussRecurrentPolicy, RecurrentCriticEnsemble),
    ],
)
@pytest.mark.parametrize("delayed", [False, True])
def test_default_updates_and_optional_delays_keep_entropy_decay_running(
    monkeypatch, backend, policy_type, critic_type, delayed
):
    policy = policy_type(encoder=None, decoder=None, bijector=None)
    critics = critic_type(encoder=None, heads=None, num_heads=2)
    targets = critic_type(encoder=None, heads=None, num_heads=2)
    monkeypatch.setattr(backend, "init_policy_state", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(backend, "init_critic_state", lambda **kw: None)
    monkeypatch.setattr(backend, "init_proposal_state", lambda **kw: None)
    monkeypatch.setattr(backend, "make_warmup_policy", lambda *args: policy)
    monkeypatch.setattr(backend, "collect_rollout", lambda **kw: None)
    buffer = SimpleNamespace(
        init=lambda: None,
        ready=lambda *args: True,
        insert=lambda *args: None,
        sample_transitions=lambda *args: None,
        sample_windows=lambda *args: None,
    )
    monkeypatch.setattr(backend, "ReplayBuffer", lambda **kw: buffer)
    flags, entropy_targets, reports = [], [], []

    def update(**kwargs):
        active = kwargs["update_policy"]
        flags.append(active)
        entropy_targets.append(float(kwargs["entropy_state"].target))
        return {"policy/updated": jnp.asarray(active)}

    monkeypatch.setattr(backend, "training_step", update)
    timing: UpdateTiming = {"num_critic_warmup_epochs": 1, "policy_update_interval": 2} if delayed else {}
    actor_critic(
        jax.random.PRNGKey(0),
        policy,
        critics,
        targets,
        cast(BeliefDynamics, SimpleNamespace(obs_dim=1, design_dim=1)),
        lambda *args: jnp.asarray(0.0),
        alpha=0.9,
        num_time_steps=2,
        num_sim_envs=1,
        max_buffer_size=2,
        min_buffer_size=1,
        num_learning_epochs=5,
        num_shared_updates=3,
        shared_batch_size=1,
        num_design_samples=1,
        entropy_decay_rate=0.1,
        metrics_callback=lambda epoch, metrics: reports.append(metrics),
        **timing,
    )
    expected_flags = [False] * 3 + [False, True] * 6 if delayed else [True] * 15
    expected_targets = [-1, -1, -1.1, -1.2, -1.3] if delayed else [-1, -1.1, -1.2, -1.3, -1.4]
    assert flags == expected_flags
    np.testing.assert_allclose(entropy_targets, np.repeat(expected_targets, 3), atol=1e-6)
    assert len(reports) == 5
    assert sum(int(jnp.sum(metrics["policy/updated"])) for metrics in reports) == sum(expected_flags)


@pytest.mark.parametrize("warmup, interval", [(-1, 1), (6, 1), (0, 0), (0, True)])
def test_invalid_update_timing_fails_before_training(warmup, interval):
    with pytest.raises(ValueError):
        validate_update_schedule(5, warmup, interval)
