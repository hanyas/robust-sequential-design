"""Episode-major replay buffer with windowed, per-step, and belief-step views."""

from __future__ import annotations

from typing import NamedTuple

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.types import Belief
from rsed.types import Rollout


class EpisodeBatch(NamedTuple):
    """A sampled, possibly-windowed, batch of episodes in time-major layout.

    Fields:
        observations: Array
            Shape (W + L + 1, N, obs_dim).
        designs: Array
            Shape (W + L + 1, N, design_dim). ``designs[t]`` is the
            design preceding ``observations[t]``; index 0 carries the
            zero design prepended at insert.
        reward: Array
            Per-step reward, shape (W + L, N).
        continuation: Array
            Shape (W + L, N). 1.0 if the episode continues after transition t,
            0.0 at the episode's terminal transition.
        loss_mask: Array
            Shape (W + L, N). 1.0 on training positions, 0.0 on burn-in.
    """

    observations: Array
    designs: Array
    reward: Array
    continuation: Array
    loss_mask: Array

    @property
    def design(self) -> Array:
        """Designs taken at each window step, shape (W + L, N, design_dim)."""
        return self.designs[1:]


class StepBatch(NamedTuple):
    """A flat batch of transitions, each viewed against its episode caches.

    Fields:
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
        loss_mask: Array
            Shape (B,), all ones.
    """

    observations: Array
    designs: Array
    time_index: Array
    design: Array
    reward: Array
    continuation: Array
    loss_mask: Array


class BeliefStepBatch(NamedTuple):
    """A flat batch of belief-space transitions.

    Fields:
        belief: SMCBelief | KalmanBelief
            Belief at the current decision time, leaves with leading
            shape (B, ...).
        observation: Array
            Observation entering the current decision time, shape
            (B, obs_dim).
        design: Array
            Design chosen at the current decision time, shape
            (B, design_dim).
        reward: Array
            Per-step reward, shape (B,).
        next_belief: SMCBelief | KalmanBelief
            Belief after the env step, leaves with leading shape (B, ...).
        next_observation: Array
            Observation after the env step, shape (B, obs_dim).
        continuation: Array
            Shape (B,). 1.0 if the episode continues after this step,
            0.0 at the episode's terminal transition.
        loss_mask: Array
            Shape (B,), all ones.
    """

    belief: Belief
    observation: Array
    design: Array
    reward: Array
    next_belief: Belief
    next_observation: Array
    continuation: Array
    loss_mask: Array


class ReplayBufferState(NamedTuple):
    """Device-resident ring state of a ``ReplayBuffer``.

    Fields:
        observations: Array
            Ring storage, shape (capacity, T + 1, obs_dim).
        designs: Array
            Ring storage, shape (capacity, T + 1, design_dim) with a zero
            design prepended at index 0.
        rewards: Array
            Ring storage, shape (capacity, T).
        beliefs: SMCBelief | KalmanBelief | None
            Per-step beliefs, leaves with leading shape (capacity, T + 1);
            ``None`` when the buffer does not store beliefs.
        size: Array
            Episodes stored so far (scalar int32, capped at capacity).
        ptr: Array
            Next write position (scalar int32).
    """

    observations: Array
    designs: Array
    rewards: Array
    beliefs: Belief | None
    size: Array
    ptr: Array


class ReplayBuffer:
    """Device-resident ring buffer over fixed-length episodes.

    Stores whole episodes exactly as ``Rollout`` lays them out and serves
    them through three views: time-major windows (``sample_windows``),
    flat per-step transitions (``sample_steps``), and flat belief-space
    transitions (``sample_belief_steps``, requires ``belief_template``).
    """

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
        window_length: int = 0,
        burn_in_length: int = 0,
        belief_template: Belief | None = None,
    ):
        """Store the ring geometry, the loss mask, and the belief template.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            capacity: int
                Maximum number of episodes stored.
            num_time_steps: int
                Number of transitions per episode (T).
            window_length: int
                L, size of the loss-contributing tail of each windowed
                sample. Pass 0 or ``num_time_steps`` for full-episode mode.
            burn_in_length: int
                W, size of the encoder-warmup prefix. Only valid when
                ``window_length > 0`` and ``W + L <= num_time_steps``.
            belief_template: SMCBelief | KalmanBelief | None
                A single belief with no leading batch axis (e.g. from
                ``dynamics.init_belief``); sizes the per-step belief
                storage, preserving leaf shapes and dtypes. ``None``
                disables belief storage.
        """
        self.capacity = int(capacity)
        self.num_time_steps = int(num_time_steps)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)

        L = int(window_length) if window_length > 0 else int(num_time_steps)
        W = int(burn_in_length)
        if W + L > self.num_time_steps:
            raise ValueError(f"burn_in_length + window_length = {W + L} exceeds num_time_steps {self.num_time_steps}")

        self.window_length = L
        self.burn_in_length = W
        self.total_window = W + L
        self.max_start = self.num_time_steps - self.total_window  # inclusive
        self._loss_mask = jnp.concatenate([jnp.zeros((W,)), jnp.ones((L,))])
        self._belief_template = belief_template

    def init(self) -> ReplayBufferState:
        """Allocate an empty device-resident ring state.

        Returns:
            ReplayBufferState
                Zero-filled ring with ``size = ptr = 0``.
        """
        cap = self.capacity
        num_time_steps = self.num_time_steps

        def _alloc(leaf):
            arr = jnp.asarray(leaf)
            return jnp.zeros((cap, num_time_steps + 1, *arr.shape), arr.dtype)

        return ReplayBufferState(
            observations=jnp.zeros((cap, num_time_steps + 1, self.obs_dim)),
            designs=jnp.zeros((cap, num_time_steps + 1, self.design_dim)),
            rewards=jnp.zeros((cap, num_time_steps)),
            beliefs=jax.tree.map(_alloc, self._belief_template),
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
        return state.size >= min_episodes

    def insert(self, state: ReplayBufferState, rollout: Rollout) -> ReplayBufferState:
        """Insert a batch of parallel episodes at the wrapped positions.

        Args:
            state: ReplayBufferState
                Current ring state.
            rollout: Rollout
                Batch-major episodes; ``beliefs`` is required when the
                buffer stores beliefs and ignored otherwise.

        Returns:
            ReplayBufferState
                Ring state with the episodes written and ``size`` / ``ptr``
                advanced.
        """
        obs = rollout.observations
        des = rollout.designs
        n = obs.shape[0]
        des_padded = jnp.concatenate([jnp.zeros((n, 1, self.design_dim), des.dtype), des], axis=1)
        idx = (state.ptr + jnp.arange(n)) % self.capacity

        beliefs = state.beliefs
        if self._belief_template is not None:
            if rollout.beliefs is None:
                raise ValueError("this buffer stores beliefs but the inserted rollout carries none.")
            beliefs = jax.tree.map(lambda buf, new: buf.at[idx].set(new), state.beliefs, rollout.beliefs)

        return state._replace(
            observations=state.observations.at[idx].set(obs),
            designs=state.designs.at[idx].set(des_padded),
            rewards=state.rewards.at[idx].set(rollout.rewards),
            beliefs=beliefs,
            ptr=(state.ptr + n) % self.capacity,
            size=jnp.minimum(state.size + n, self.capacity),
        )

    def sample_windows(self, state: ReplayBufferState, key: Array, batch_size: int) -> EpisodeBatch:
        """Draw ``batch_size`` windows in time-major layout (device-resident gather).

        Args:
            state: ReplayBufferState
                Current ring state.
            key: Array
                Sampling key for episode and start indices.
            batch_size: int
                Number of windows to draw (N).

        Returns:
            EpisodeBatch
                Time-major windows with observations, designs, rewards, the
                continuation indicator, and the loss mask attached.
        """
        ep_key, start_key = random.split(key)
        ep_idx = random.randint(ep_key, (batch_size,), 0, state.size)
        starts = random.randint(start_key, (batch_size,), 0, self.max_start + 1)

        total = self.total_window
        obs_time = starts[:, None] + jnp.arange(total + 1)[None, :]  # (N, total+1)
        rew_time = starts[:, None] + jnp.arange(total)[None, :]  # (N, total)
        ep_col = ep_idx[:, None]

        obs = state.observations[ep_col, obs_time]  # (N, total+1, obs_dim)
        des = state.designs[ep_col, obs_time]  # (N, total+1, design_dim)
        rew = state.rewards[ep_col, rew_time]  # (N, total)

        # continuation[t, n] = 0 at the episode's terminal transition
        # (starts[n] + t + 1 == num_time_steps), else 1.
        t_col = jnp.arange(total)[:, None]
        s_row = starts[None, :]
        continuation = (s_row + t_col + 1 < self.num_time_steps).astype(jnp.float32)

        return EpisodeBatch(
            observations=jnp.swapaxes(obs, 0, 1),
            designs=jnp.swapaxes(des, 0, 1),
            reward=jnp.swapaxes(rew, 0, 1),
            continuation=continuation,
            loss_mask=jnp.broadcast_to(self._loss_mask[:, None], (total, batch_size)),
        )

    def sample_steps(self, state: ReplayBufferState, key: Array, batch_size: int) -> StepBatch:
        """Draw ``batch_size`` transitions uniformly over (episode, step) pairs.

        Args:
            state: ReplayBufferState
                Current ring state.
            key: Array
                Sampling key.
            batch_size: int
                Number of rows to draw (B).

        Returns:
            StepBatch
                Flat transitions carrying each row's full episode caches
                and its decision time.
        """
        ep_key, time_key = random.split(key)
        ep_idx = random.randint(ep_key, (batch_size,), 0, state.size)
        time_index = random.randint(time_key, (batch_size,), 0, self.num_time_steps)

        return StepBatch(
            observations=state.observations[ep_idx],
            designs=state.designs[ep_idx, 1:],
            time_index=time_index,
            design=state.designs[ep_idx, time_index + 1],
            reward=state.rewards[ep_idx, time_index],
            continuation=(time_index + 1 < self.num_time_steps).astype(jnp.float32),
            loss_mask=jnp.ones((batch_size,)),
        )

    def sample_belief_steps(self, state: ReplayBufferState, key: Array, batch_size: int) -> BeliefStepBatch:
        """Draw ``batch_size`` belief-space transitions uniformly over (episode, step) pairs.

        Args:
            state: ReplayBufferState
                Current ring state.
            key: Array
                Sampling key.
            batch_size: int
                Number of rows to draw (B).

        Returns:
            BeliefStepBatch
                Flat transitions with the pre- and post-step beliefs and
                observations.
        """
        if self._belief_template is None:
            raise ValueError("this buffer does not store beliefs; construct it with a belief_template.")

        ep_key, time_key = random.split(key)
        ep_idx = random.randint(ep_key, (batch_size,), 0, state.size)
        time_index = random.randint(time_key, (batch_size,), 0, self.num_time_steps)

        return BeliefStepBatch(
            belief=jax.tree.map(lambda leaf: leaf[ep_idx, time_index], state.beliefs),
            observation=state.observations[ep_idx, time_index],
            design=state.designs[ep_idx, time_index + 1],
            reward=state.rewards[ep_idx, time_index],
            next_belief=jax.tree.map(lambda leaf: leaf[ep_idx, time_index + 1], state.beliefs),
            next_observation=state.observations[ep_idx, time_index + 1],
            continuation=(time_index + 1 < self.num_time_steps).astype(jnp.float32),
            loss_mask=jnp.ones((batch_size,)),
        )
