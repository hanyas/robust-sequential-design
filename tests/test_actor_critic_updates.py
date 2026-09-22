"""Exercise real optimizer updates and check the critic used by the actor."""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from distrax import Block
from flax import nnx

from robayesed.arch import MLP
from robayesed.arch import PoolingEncoder
from robayesed.arch import RecurrentEncoder
from robayesed.bamdp import _rsac_core
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.buffer import ReplayBuffer
from robayesed.buffer import TransitionBatch
from robayesed.critic import CriticHead
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.critic import create_recurrent_critic_ensemble
from robayesed.policy import GaussDecoder
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import GaussRecurrentPolicy
from robayesed.policy import Tanh
from robayesed.tokenizer import PairTokenizer
from robayesed.types import Rollout

BACKENDS = [_rsac_pooling, _rsac_recurrent, importlib.import_module("robayesed.mdp.actor_critic")]


@pytest.mark.parametrize("backend", BACKENDS, ids=["pooling", "recurrent", "mdp"])
def test_actor_uses_updated_critic_encoder_and_heads(backend, monkeypatch):
    pooling = backend is _rsac_pooling
    if pooling:
        encoder_factory = lambda rngs: PoolingEncoder(PairTokenizer(1, 1), (4,), 4, rngs=rngs)
        policy = GaussPoolingPolicy(
            encoder_factory(nnx.Rngs(1)),
            GaussDecoder(6, (4,), 1, rngs=nnx.Rngs(2)),
            Block(Tanh(), ndims=1),
        )
        critics = create_pooling_critic_ensemble(
            encoder_factory,
            lambda rngs: CriticHead(MLP(7, (4,), 1, rngs=rngs)),
            rngs=nnx.Rngs(3),
        )
    else:
        encoder_factory = lambda rngs: RecurrentEncoder(1, 1, (4,), (4,), rngs=rngs)
        policy = GaussRecurrentPolicy(
            encoder_factory(nnx.Rngs(1)),
            GaussDecoder(4, (4,), 1, rngs=nnx.Rngs(2)),
            Block(Tanh(), ndims=1),
        )
        critics = create_recurrent_critic_ensemble(
            encoder_factory,
            lambda rngs: CriticHead(MLP(5, (4,), 1, rngs=rngs)),
            rngs=nnx.Rngs(3),
        )
    policy_state = _rsac_core.init_policy_state(policy, learning_rate=0.01)
    critic_state = _rsac_core.init_critic_state(critics, nnx.clone(critics), polyak_step=0.1, learning_rate=0.1)
    entropy_state = _rsac_core.init_entropy_state(0.05, design_dim=1, learning_rate=None)
    rollout = Rollout(
        observations=jnp.array([[[0.2], [0.7], [-0.4]], [[0.5], [-0.3], [0.8]]]),
        designs=jnp.array([[[0.2], [-0.4]], [[0.1], [0.5]]]),
        rewards=jnp.array([[1.0, 2.0], [0.5, 1.5]]),
        beliefs=None,
    )
    replay = ReplayBuffer(1, 1, capacity=2, num_time_steps=2)
    replay_state = replay.insert(replay.init(), rollout)
    sample = replay.sample_transitions if pooling else replay.sample_windows
    batch = sample(replay_state, jax.random.PRNGKey(4), 4)
    if pooling:
        # Include nonempty histories deterministically: an all-t=0 sample gives
        # the pooling encoder no gradient and cannot expose stale features.
        batch = TransitionBatch(
            rollout.observations,
            rollout.designs,
            jnp.ones(2, dtype=jnp.int32),
            rollout.designs[:, 1],
            rollout.rewards[:, 1],
            jnp.zeros(2),
        )

    def encode(model):
        if isinstance(batch, TransitionBatch):
            mask = _rsac_pooling.step_mask(batch.time_index, batch.designs.shape[-2])
            return model.encode(batch.observations, batch.designs, mask)
        return model.encode_pathwise(batch.observations, batch.designs)[:-1]

    before = encode(critics)
    original_policy_loss = backend.policy_loss

    def observed_policy_loss(**kwargs):
        loss, _ = original_policy_loss(**kwargs)
        discrepancy = jnp.max(jnp.abs(kwargs["critic_hidden"] - encode(kwargs["critics"])))
        # Surface an observation from inside the compiled optimizer step.
        return loss, discrepancy

    monkeypatch.setattr(backend, "policy_loss", observed_policy_loss)
    metrics = backend.training_step(
        jax.random.PRNGKey(5),
        batch,
        policy_state,
        critic_state,
        entropy_state,
        risk_param=-0.25,
        discount=1.0,
        num_design_samples=2,
    )
    assert jnp.isfinite(metrics["critic/loss"])
    assert not jnp.allclose(before, encode(critics)), "the test must actually update the encoder"
    np.testing.assert_allclose(metrics["policy/log_prob"], 0.0, atol=1e-6)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(nnx.state(policy, nnx.Param)))
