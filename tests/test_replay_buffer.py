"""ReplayBuffer views against hand-indexed episode content."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from robayesed.buffer import ReplayBuffer
from robayesed.types import Rollout


def _coded_rollout(num_episodes: int, num_time_steps: int, offset: int = 0) -> Rollout:
    """Episodes whose entries encode their own coordinates.

    ``observations[n, t] = 1000 * (n + offset) + t`` and analogously for
    designs (with +0.25) and rewards (with +0.5).
    """
    n_idx = jnp.arange(num_episodes)[:, None] + offset
    t_obs = jnp.arange(num_time_steps + 1)[None, :]
    t_step = jnp.arange(num_time_steps)[None, :]
    return Rollout(
        observations=(1000.0 * n_idx + t_obs)[..., None],
        designs=(1000.0 * n_idx + t_step + 0.25)[..., None],
        rewards=1000.0 * n_idx + t_step + 0.5,
        beliefs=None,
    )


def test_step_sampling_matches_hand_indexed_values() -> None:
    """Step rows gather the design/reward/continuation the stored-mask path recovered."""
    num_episodes, num_time_steps, batch_size = 5, 6, 256
    buffer = ReplayBuffer(obs_dim=1, design_dim=1, capacity=8, num_time_steps=num_time_steps)
    state = buffer.insert(buffer.init(), _coded_rollout(num_episodes, num_time_steps))

    batch = buffer.sample_transitions(state, random.PRNGKey(2), batch_size)
    assert batch.observations.shape == (batch_size, num_time_steps + 1, 1)
    assert batch.designs.shape == (batch_size, num_time_steps, 1)

    episode = jnp.floor(batch.observations[:, 0, 0] / 1000.0)
    t = batch.time_index.astype(jnp.float32)
    assert jnp.allclose(batch.design[:, 0], 1000.0 * episode + t + 0.25)
    assert jnp.allclose(batch.reward, 1000.0 * episode + t + 0.5)
    assert jnp.allclose(batch.continuation, (batch.time_index + 1 < num_time_steps).astype(jnp.float32))

    # The gathered design equals the old stored-mask recovery
    # sum((next_mask - mask) * designs) with mask = arange(T) < t.
    mask = (jnp.arange(num_time_steps)[None, :] < batch.time_index[:, None]).astype(jnp.float32)
    next_mask = (jnp.arange(num_time_steps)[None, :] < batch.time_index[:, None] + 1).astype(jnp.float32)
    recovered = jnp.sum((next_mask - mask)[..., None] * batch.designs, axis=-2)
    assert jnp.allclose(batch.design, recovered)


def test_ring_wraparound_overwrites_oldest_episodes() -> None:
    """Inserting past capacity wraps the pointer and keeps the newest episodes."""
    num_time_steps, capacity = 4, 4
    buffer = ReplayBuffer(obs_dim=1, design_dim=1, capacity=capacity, num_time_steps=num_time_steps)
    state = buffer.insert(buffer.init(), _coded_rollout(3, num_time_steps, offset=0))
    state = buffer.insert(state, _coded_rollout(3, num_time_steps, offset=3))

    assert int(state.size) == capacity
    assert int(state.ptr) == 2
    stored = jnp.floor(state.observations[:, 0, 0] / 1000.0)
    assert jnp.allclose(stored, jnp.asarray([4.0, 5.0, 2.0, 3.0]))


def test_oversized_insert_keeps_latest_episodes_in_ring_order():
    buffer = ReplayBuffer(1, 1, capacity=3, num_time_steps=2)
    state = buffer.insert(buffer.init(), _coded_rollout(2, 2))
    state = buffer.insert(state, _coded_rollout(8, 2, offset=2))
    assert int(state.size) == 3
    assert int(state.ptr) == 1
    np.testing.assert_allclose(state.observations[:, 0, 0], [9000, 7000, 8000])
    np.testing.assert_allclose(state.designs[:, 1, 0], [9000.25, 7000.25, 8000.25])
    np.testing.assert_allclose(state.rewards[:, 0], [9000.5, 7000.5, 8000.5])


@pytest.mark.parametrize("min_episodes", [0, 4])
def test_invalid_warmup_threshold_fails_before_training(min_episodes):
    buffer = ReplayBuffer(1, 1, capacity=3, num_time_steps=2)
    with pytest.raises(ValueError, match="min_episodes"):
        buffer.ready(buffer.init(), min_episodes)
