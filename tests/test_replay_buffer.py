"""ReplayBuffer views against hand-indexed episode content.

Episodes are filled with content that encodes its own (episode, step)
coordinates, so every sampled batch can be checked cell by cell: window
sampling must reproduce the old EpisodeBuffer semantics (zero-prepended
designs, burn-in loss mask, terminal continuation), step sampling must
gather the design/reward/continuation the old stored-mask path recovered,
and belief-step sampling must pair each step's belief with the same
episode's next-step belief.
"""

from __future__ import annotations

import jax
from jax import random
import jax.numpy as jnp
import pytest

from rsed.buffer import ReplayBuffer
from rsed.types import Rollout
from rsed.types import SMCBelief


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


def _coded_beliefs(num_episodes: int, num_time_steps: int, num_particles: int, param_dim: int) -> SMCBelief:
    """A belief per (episode, step) whose leaves encode their coordinates."""
    code = 1000.0 * jnp.arange(num_episodes)[:, None] + jnp.arange(num_time_steps + 1)[None, :]
    particles = jnp.broadcast_to(
        code[..., None, None],
        (num_episodes, num_time_steps + 1, num_particles, param_dim),
    )
    flat = jnp.broadcast_to(code[..., None], (num_episodes, num_time_steps + 1, num_particles))
    return SMCBelief(
        particles=particles,
        log_weights=flat,
        weights=flat,
        ancestors=code[..., None].astype(jnp.int32) + jnp.zeros((num_particles,), jnp.int32),
        log_prior=flat,
        cumulative_loglik=flat,
    )


def test_window_sampling_matches_episode_semantics() -> None:
    """Full-episode windows carry zero-prepended designs, terminal continuation, all-ones loss mask."""
    num_episodes, num_time_steps, batch_size = 5, 6, 64
    buffer = ReplayBuffer(obs_dim=1, design_dim=1, capacity=8, num_time_steps=num_time_steps)
    state = buffer.insert(buffer.init(), _coded_rollout(num_episodes, num_time_steps))
    assert bool(buffer.ready(state, num_episodes))

    batch = buffer.sample_windows(state, random.PRNGKey(0), batch_size)
    assert batch.observations.shape == (num_time_steps + 1, batch_size, 1)
    assert batch.designs.shape == (num_time_steps + 1, batch_size, 1)
    assert batch.reward.shape == (num_time_steps, batch_size)

    episode = jnp.floor(batch.observations[0, :, 0] / 1000.0)
    assert jnp.all(batch.designs[0] == 0.0)
    assert jnp.all(batch.design == batch.designs[1:])
    for t in range(num_time_steps):
        assert jnp.allclose(batch.observations[t + 1, :, 0], 1000.0 * episode + t + 1)
        assert jnp.allclose(batch.design[t, :, 0], 1000.0 * episode + t + 0.25)
        assert jnp.allclose(batch.reward[t], 1000.0 * episode + t + 0.5)
    assert jnp.all(batch.continuation[:-1] == 1.0)
    assert jnp.all(batch.continuation[-1] == 0.0)
    assert jnp.all(batch.loss_mask == 1.0)


def test_window_sampling_burn_in_geometry() -> None:
    """Windowed sampling masks the burn-in prefix and stays inside the episode."""
    num_episodes, num_time_steps, batch_size = 4, 8, 128
    window_length, burn_in_length = 3, 2
    buffer = ReplayBuffer(
        obs_dim=1,
        design_dim=1,
        capacity=8,
        num_time_steps=num_time_steps,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )
    state = buffer.insert(buffer.init(), _coded_rollout(num_episodes, num_time_steps))

    batch = buffer.sample_windows(state, random.PRNGKey(1), batch_size)
    total = window_length + burn_in_length
    assert batch.observations.shape == (total + 1, batch_size, 1)
    assert jnp.all(batch.loss_mask[:burn_in_length] == 0.0)
    assert jnp.all(batch.loss_mask[burn_in_length:] == 1.0)

    episode = jnp.floor(batch.reward[0] / 1000.0)
    start = batch.reward[0] - 1000.0 * episode - 0.5
    assert jnp.all(start >= 0) and jnp.all(start + total <= num_time_steps)
    # continuation flags exactly the windows whose last transition is terminal.
    assert jnp.all(batch.continuation[:-1] == 1.0)
    assert jnp.allclose(batch.continuation[-1], (start + total < num_time_steps).astype(jnp.float32))


def test_step_sampling_matches_hand_indexed_values() -> None:
    """Step rows gather the design/reward/continuation the stored-mask path recovered."""
    num_episodes, num_time_steps, batch_size = 5, 6, 256
    buffer = ReplayBuffer(obs_dim=1, design_dim=1, capacity=8, num_time_steps=num_time_steps)
    state = buffer.insert(buffer.init(), _coded_rollout(num_episodes, num_time_steps))

    batch = buffer.sample_steps(state, random.PRNGKey(2), batch_size)
    assert batch.observations.shape == (batch_size, num_time_steps + 1, 1)
    assert batch.designs.shape == (batch_size, num_time_steps, 1)

    episode = jnp.floor(batch.observations[:, 0, 0] / 1000.0)
    t = batch.time_index.astype(jnp.float32)
    assert jnp.allclose(batch.design[:, 0], 1000.0 * episode + t + 0.25)
    assert jnp.allclose(batch.reward, 1000.0 * episode + t + 0.5)
    assert jnp.allclose(batch.continuation, (batch.time_index + 1 < num_time_steps).astype(jnp.float32))
    assert jnp.all(batch.loss_mask == 1.0)

    # The gathered design equals the old stored-mask recovery
    # sum((next_mask - mask) * designs) with mask = arange(T) < t.
    mask = (jnp.arange(num_time_steps)[None, :] < batch.time_index[:, None]).astype(jnp.float32)
    next_mask = (jnp.arange(num_time_steps)[None, :] < batch.time_index[:, None] + 1).astype(jnp.float32)
    recovered = jnp.sum((next_mask - mask)[..., None] * batch.designs, axis=-2)
    assert jnp.allclose(batch.design, recovered)


def test_belief_step_sampling_pairs_adjacent_beliefs() -> None:
    """next_belief at (episode, t) is the same episode's belief at t + 1, on every leaf."""
    num_episodes, num_time_steps, batch_size = 4, 5, 128
    num_particles, param_dim = 8, 3
    beliefs = _coded_beliefs(num_episodes, num_time_steps, num_particles, param_dim)
    template = jax.tree.map(lambda leaf: leaf[0, 0], beliefs)

    buffer = ReplayBuffer(
        obs_dim=1,
        design_dim=1,
        capacity=8,
        num_time_steps=num_time_steps,
        belief_template=template,
    )
    rollout = _coded_rollout(num_episodes, num_time_steps)._replace(beliefs=beliefs)
    state = buffer.insert(buffer.init(), rollout)

    batch = buffer.sample_belief_steps(state, random.PRNGKey(3), batch_size)
    episode = jnp.floor(batch.observation[:, 0] / 1000.0)
    t = batch.observation[:, 0] - 1000.0 * episode

    code = 1000.0 * episode + t
    assert jnp.allclose(batch.belief.particles[:, 0, 0], code)
    assert jnp.allclose(batch.belief.log_weights[:, 0], code)
    assert jnp.allclose(batch.next_belief.particles[:, 0, 0], code + 1.0)
    assert jnp.allclose(batch.next_observation[:, 0], code + 1.0)
    assert jnp.allclose(batch.design[:, 0], code + 0.25)
    assert jnp.allclose(batch.reward, code + 0.5)
    assert jnp.allclose(batch.continuation, (t + 1 < num_time_steps).astype(jnp.float32))

    def _adjacent(curr, nxt):
        assert jnp.allclose(nxt.astype(jnp.float32), curr.astype(jnp.float32) + 1.0)

    jax.tree.map(_adjacent, batch.belief, batch.next_belief)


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


def test_belief_storage_guards() -> None:
    """Belief-storing buffers reject belief-free rollouts; belief-free buffers reject the belief view."""
    num_time_steps = 3
    beliefs = _coded_beliefs(2, num_time_steps, num_particles=4, param_dim=2)
    template = jax.tree.map(lambda leaf: leaf[0, 0], beliefs)

    storing = ReplayBuffer(
        obs_dim=1, design_dim=1, capacity=4, num_time_steps=num_time_steps, belief_template=template
    )
    with pytest.raises(ValueError, match="carries none"):
        storing.insert(storing.init(), _coded_rollout(2, num_time_steps))

    plain = ReplayBuffer(obs_dim=1, design_dim=1, capacity=4, num_time_steps=num_time_steps)
    state = plain.insert(plain.init(), _coded_rollout(2, num_time_steps))
    with pytest.raises(ValueError, match="does not store beliefs"):
        plain.sample_belief_steps(state, random.PRNGKey(0), 4)
