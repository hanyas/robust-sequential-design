"""Episode replay buffer for off-policy RSAC training."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import PRNGKey


class Episode(NamedTuple):
    """A single BAMDP episode stored in the replay buffer.

    Attributes:
        observations: Array
            Time-major observations, shape (T+1, obs_dim).
        designs: Array
            Padded designs, shape (T+1, design_dim).
            designs[0] = zeros; designs[t+1] = action at step t.
        log_potentials: Array
            Per-step log-potentials rho_t = log Psi_t, shape (T,).
        log_probs: Array
            Policy log-probabilities log pi(xi_t | h_t), shape (T,).
            Stored for diagnostics; not used by the learner.
    """

    observations: Array
    designs: Array
    log_potentials: Array
    log_probs: Array


class ReplayBuffer(NamedTuple):
    """Fixed-size circular buffer of episodes.

    Attributes:
        episodes: Episode
            Batched episode data with leading dimension max_size.
        size: Array
            Scalar int32, current number of stored episodes.
        cursor: Array
            Scalar int32, next write position.
    """

    episodes: Episode
    size: Array
    cursor: Array


def create_replay_buffer(
    max_size: int,
    num_time_steps: int,
    obs_dim: int,
    design_dim: int,
) -> ReplayBuffer:
    """Allocate an empty replay buffer."""
    return ReplayBuffer(
        episodes=Episode(
            observations=jnp.zeros((max_size, num_time_steps + 1, obs_dim)),
            designs=jnp.zeros((max_size, num_time_steps + 1, design_dim)),
            log_potentials=jnp.zeros((max_size, num_time_steps)),
            log_probs=jnp.zeros((max_size, num_time_steps)),
        ),
        size=jnp.int32(0),
        cursor=jnp.int32(0),
    )


def add_episodes(
    buffer: ReplayBuffer,
    episodes: Episode,
    max_size: int,
) -> ReplayBuffer:
    """Insert a batch of episodes into the circular buffer.

    Args:
        buffer: Current replay buffer.
        episodes: Batch of episodes with leading dim = num_new.
        max_size: Static max buffer size for modular arithmetic.

    Returns:
        Updated ReplayBuffer.
    """
    num_new = episodes.observations.shape[0]
    indices = (buffer.cursor + jnp.arange(num_new)) % max_size

    new_episodes = jax.tree.map(
        lambda buf, new: buf.at[indices].set(new),
        buffer.episodes,
        episodes,
    )
    new_size = jnp.minimum(buffer.size + num_new, max_size)
    new_cursor = (buffer.cursor + num_new) % max_size

    return buffer._replace(
        episodes=new_episodes,
        size=new_size,
        cursor=new_cursor,
    )


def sample_episodes(
    rng_key: PRNGKey,
    buffer: ReplayBuffer,
    batch_size: int,
) -> Episode:
    """Sample a random batch of episodes from the buffer.

    Args:
        rng_key: Random key.
        buffer: Current replay buffer.
        batch_size: Number of episodes to sample.

    Returns:
        Episode batch with leading dimension batch_size.
    """
    indices = random.randint(rng_key, (batch_size,), 0, buffer.size)
    return jax.tree.map(lambda x: x[indices], buffer.episodes)
