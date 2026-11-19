"""Episode-major replay buffer with a per-step transition view."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.types import Rollout


class TransitionBatch(NamedTuple):
    """A flat batch of transitions, each viewed against its episode caches.

    Attributes:
        observations: Array
            Per-row observation trajectory, shape (B, T + 1, obs_dim).
        designs: Array
            Per-row design trajectory, shape (B, T, design_dim).
        time_index: Array
            Decision time of each row, shape (B,), int32. The current
            state has ``time_index`` completed transitions.
        design: Array
            Design chosen at ``time_index``, shape (B, design_dim).
        reward: Array
            Per-step reward, shape (B,).
        continuation: Array
            Shape (B,). 1.0 if the episode continues after this step,
            0.0 at the episode's terminal transition.
    """

    observations: Array
    designs: Array
    time_index: Array
    design: Array
    reward: Array
    continuation: Array


class ReplayBufferState(NamedTuple):
    """Device-resident ring state of a ``ReplayBuffer``.

    Attributes:
        observations: Array
            Ring storage, shape (capacity, T + 1, obs_dim).
        designs: Array
            Ring storage, shape (capacity, T + 1, design_dim) with a zero
            design prepended at index 0.
        rewards: Array
            Ring storage, shape (capacity, T).
        size: Array
            Episodes stored so far (scalar int32, capped at capacity).
        ptr: Array
            Next write position (scalar int32).
    """

    observations: Array
    designs: Array
    rewards: Array
    size: Array
    ptr: Array


class ReplayBuffer:
    """Device-resident ring buffer over fixed-length episodes.

    Stores whole episodes exactly as ``Rollout`` lays them out and serves
    them as flat per-step transitions (``sample_transitions``).
    """

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
    ):
        """Store the ring geometry.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            capacity: int
                Maximum number of episodes stored.
            num_time_steps: int
                Number of transitions per episode (T).
        """
        self.capacity = int(capacity)
        self.num_time_steps = int(num_time_steps)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)

        if min(self.capacity, self.num_time_steps, self.obs_dim, self.design_dim) <= 0:
            raise ValueError("capacity, num_time_steps, obs_dim and design_dim must be positive")

    def init(self) -> ReplayBufferState:
        """Allocate an empty device-resident ring state.

        Returns:
            ReplayBufferState
                Zero-filled ring with ``size = ptr = 0``.
        """
        cap = self.capacity
        num_time_steps = self.num_time_steps
        return ReplayBufferState(
            observations=jnp.zeros((cap, num_time_steps + 1, self.obs_dim)),
            designs=jnp.zeros((cap, num_time_steps + 1, self.design_dim)),
            rewards=jnp.zeros((cap, num_time_steps)),
            size=jnp.zeros((), jnp.int32),
            ptr=jnp.zeros((), jnp.int32),
        )

    def ready(self, state: ReplayBufferState, min_episodes: int) -> Array:
        """Whether the ring holds at least ``min_episodes`` episodes.

        Args:
            state: ReplayBufferState
                Current ring state.
            min_episodes: int
                Required number of stored episodes.

        Returns:
            Array
                Boolean scalar.
        """
        if not 1 <= min_episodes <= self.capacity:
            raise ValueError("min_episodes must be between one and the replay capacity")
        return state.size >= min_episodes

    def insert(self, state: ReplayBufferState, rollout: Rollout) -> ReplayBufferState:
        """Insert a batch of parallel episodes at the wrapped positions.

        Args:
            state: ReplayBufferState
                Current ring state.
            rollout: Rollout
                Batch-major episodes; the ``beliefs`` entry is ignored.

        Returns:
            ReplayBufferState
                Ring state with the episodes written and ``size`` / ``ptr``
                advanced.
        """
        obs = rollout.observations
        des = rollout.designs
        n = obs.shape[0]
        des_padded = jnp.concatenate([jnp.zeros((n, 1, self.design_dim), des.dtype), des], axis=1)
        # Keep the newest episodes without repeated scatter indices when a
        # collector batch is larger than the ring. Advance by the original n.
        start = max(n - self.capacity, 0)
        idx = (state.ptr + jnp.arange(start, n)) % self.capacity
        return state._replace(
            observations=state.observations.at[idx].set(obs[start:]),
            designs=state.designs.at[idx].set(des_padded[start:]),
            rewards=state.rewards.at[idx].set(rollout.rewards[start:]),
            ptr=(state.ptr + n) % self.capacity,
            size=jnp.minimum(state.size + n, self.capacity),
        )

    def sample_transitions(self, state: ReplayBufferState, key: Array, batch_size: int) -> TransitionBatch:
        """Draw ``batch_size`` transitions uniformly over (episode, step) pairs.

        Args:
            state: ReplayBufferState
                Current ring state.
            key: Array
                Sampling key.
            batch_size: int
                Number of rows to draw (B).

        Returns:
            TransitionBatch
                Flat transitions carrying each row's full episode caches
                and its decision time.
        """
        ep_key, time_key = random.split(key)
        ep_idx = random.randint(ep_key, (batch_size,), 0, state.size)
        time_index = random.randint(time_key, (batch_size,), 0, self.num_time_steps)

        return TransitionBatch(
            observations=state.observations[ep_idx],
            designs=state.designs[ep_idx, 1:],
            time_index=time_index,
            design=state.designs[ep_idx, time_index + 1],
            reward=state.rewards[ep_idx, time_index],
            continuation=(time_index + 1 < self.num_time_steps).astype(jnp.float32),
        )
