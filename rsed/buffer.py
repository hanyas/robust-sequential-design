"""Replay buffers for the rsac variants."""

from __future__ import annotations

from typing import NamedTuple

import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import numpy as np

from rsed.types import KalmanBelief
from rsed.types import SMCBelief


class EpisodeBatch(NamedTuple):
    """A sampled, possibly-windowed, batch of episodes in time-major layout.

    Fields:
        observations: Array
            Shape (W + L + 1, N, obs_dim).
        designs: Array
            Shape (W + L + 1, N, design_dim). ``designs[t]`` is the
            design preceding ``observations[t]``; index 0 carries the
            zero design prepended by ``EpisodeBuffer.push``.
        rewards: Array
            Shape (W + L, N).
        loss_mask: Array
            Shape (W + L, N). 1.0 on training positions, 0.0 on burn-in.
        continuation: Array
            Shape (W + L, N). 1.0 if the episode continues after transition t,
            0.0 at the episode's terminal transition.
    """

    observations: Array
    designs: Array
    rewards: Array
    loss_mask: Array
    continuation: Array


class EpisodeBufferState(NamedTuple):
    """Device-resident ring state of an ``EpisodeBuffer``.

    Fields:
        observations: Array
            Ring storage, shape ``(capacity, T + 1, obs_dim)``.
        designs: Array
            Ring storage, shape ``(capacity, T + 1, design_dim)`` with a zero
            design prepended at index 0.
        rewards: Array
            Ring storage, shape ``(capacity, T)``.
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


class EpisodeBuffer:
    """Device-resident ring buffer over fixed-length episodes with windowed sampling."""

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
        window_length: int = 0,
        burn_in_length: int = 0,
    ):
        """Store the ring geometry and precompute the loss mask.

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
                L, size of the loss-contributing tail of each sample. Pass 0
                or ``num_time_steps`` for full-episode mode.
            burn_in_length: int
                W, size of the encoder-warmup prefix. Only valid when
                ``window_length > 0`` and ``W + L <= num_time_steps``.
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

    def init(self) -> EpisodeBufferState:
        """Allocate an empty device-resident ring state.

        Returns:
            EpisodeBufferState
                Zero-filled ring with ``size = ptr = 0``.
        """
        cap = self.capacity
        num_time_steps = self.num_time_steps
        return EpisodeBufferState(
            observations=jnp.zeros((cap, num_time_steps + 1, self.obs_dim)),
            designs=jnp.zeros((cap, num_time_steps + 1, self.design_dim)),
            rewards=jnp.zeros((cap, num_time_steps)),
            size=jnp.zeros((), jnp.int32),
            ptr=jnp.zeros((), jnp.int32),
        )

    def ready(self, state: EpisodeBufferState, min_episodes: int) -> Array:
        """Whether the ring holds at least ``min_episodes`` episodes.

        Args:
            state: EpisodeBufferState
                Current ring state.
            min_episodes: int
                Required number of stored episodes.

        Returns:
            Array
                Boolean scalar.
        """
        return state.size >= min_episodes

    def insert(self, state: EpisodeBufferState, episodes: dict) -> EpisodeBufferState:
        """Insert a batch of parallel episodes at the wrapped positions.

        Args:
            state: EpisodeBufferState
                Current ring state.
            episodes: dict
                ``observations`` (N, T+1, obs_dim), ``designs`` (N, T,
                design_dim), ``rewards`` (N, T).

        Returns:
            EpisodeBufferState
                Ring state with the episodes written and ``size`` / ``ptr``
                advanced.
        """
        obs = episodes["observations"]
        des = episodes["designs"]
        rew = episodes["rewards"]
        n = obs.shape[0]
        des_padded = jnp.concatenate([jnp.zeros((n, 1, self.design_dim), des.dtype), des], axis=1)
        idx = (state.ptr + jnp.arange(n)) % self.capacity
        return state._replace(
            observations=state.observations.at[idx].set(obs),
            designs=state.designs.at[idx].set(des_padded),
            rewards=state.rewards.at[idx].set(rew),
            ptr=(state.ptr + n) % self.capacity,
            size=jnp.minimum(state.size + n, self.capacity),
        )

    def sample(self, state: EpisodeBufferState, key: Array, batch_size: int) -> EpisodeBatch:
        """Draw ``batch_size`` windows in time-major layout (device-resident gather).

        Args:
            state: EpisodeBufferState
                Current ring state.
            key: Array
                Sampling key for episode and start indices.
            batch_size: int
                Number of windows to draw (N).

        Returns:
            EpisodeBatch
                Time-major windows with observations, designs, rewards, the
                loss mask, and the continuation indicator attached.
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
            rewards=jnp.swapaxes(rew, 0, 1),
            loss_mask=jnp.broadcast_to(self._loss_mask[:, None], (total, batch_size)),
            continuation=continuation,
        )


class PoolingBatch(NamedTuple):
    """A flat batch of transitions with per-row trajectory and masks.

    Fields:
        observations: Array
            Observation trajectory, shape ``(B, T + 1, obs_dim)``. Valid
            up to the latest filled slot per row; the rest is zero.
            Shared by ``mask`` (current state) and ``next_mask`` (next
            state).
        designs: Array
            Design trajectory, shape ``(B, T, design_dim)``. Same sharing
            as ``observations``.
        mask: Array
            Per-row pair-validity mask for the *current* (pre-step) state,
            shape ``(B, T)``.
        next_mask: Array
            Per-row pair-validity mask for the *next* (post-step) state,
            shape ``(B, T)``.
        reward: Array
            Per-step reward, shape ``(B,)``.
        terminal: Array
            ``1.0`` if the episode terminates after this step, shape ``(B,)``.
    """

    observations: Array
    designs: Array
    mask: Array
    next_mask: Array
    reward: Array
    terminal: Array


class PoolingBufferState(NamedTuple):
    """Device-resident ring state of a ``PoolingBuffer``.

    Fields:
        observations: Array
            Ring storage, shape ``(capacity, T + 1, obs_dim)``.
        designs: Array
            Ring storage, shape ``(capacity, T, design_dim)``.
        mask: Array
            Current-state pair-validity masks, shape ``(capacity, T)``.
        next_mask: Array
            Next-state pair-validity masks, shape ``(capacity, T)``.
        reward: Array
            Per-transition rewards, shape ``(capacity,)``.
        terminal: Array
            Terminal flags, shape ``(capacity,)``.
        size: Array
            Rows filled so far (scalar int32, capped at capacity).
        ptr: Array
            Next write position (scalar int32).
    """

    observations: Array
    designs: Array
    mask: Array
    next_mask: Array
    reward: Array
    terminal: Array
    size: Array
    ptr: Array


class PoolingBuffer:
    """Device-resident ring buffer over flat transitions with a functional state."""

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
    ):
        """Store the static ring geometry.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            capacity: int
                Maximum number of transitions stored.
            num_time_steps: int
                Episode horizon ``T`` (sizes the per-row caches).
        """
        self.capacity = int(capacity)
        self.num_time_steps = int(num_time_steps)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)

    def init(self) -> PoolingBufferState:
        """Allocate an empty device-resident ring state.

        Returns:
            PoolingBufferState
                Zero-filled ring with ``size = ptr = 0``.
        """
        cap = self.capacity
        num_time_steps = self.num_time_steps
        return PoolingBufferState(
            observations=jnp.zeros((cap, num_time_steps + 1, self.obs_dim)),
            designs=jnp.zeros((cap, num_time_steps, self.design_dim)),
            mask=jnp.zeros((cap, num_time_steps)),
            next_mask=jnp.zeros((cap, num_time_steps)),
            reward=jnp.zeros((cap,)),
            terminal=jnp.zeros((cap,)),
            size=jnp.zeros((), jnp.int32),
            ptr=jnp.zeros((), jnp.int32),
        )

    def ready(self, state: PoolingBufferState, min_transitions: int) -> Array:
        """Whether the ring holds at least ``min_transitions`` rows.

        Args:
            state: PoolingBufferState
                Current ring state.
            min_transitions: int
                Required transition count.

        Returns:
            Array
                Boolean scalar.
        """
        return state.size >= min_transitions

    def insert(self, state: PoolingBufferState, transitions: PoolingBatch) -> PoolingBufferState:
        """Write a batch of transitions into the ring at the wrapped positions.

        Args:
            state: PoolingBufferState
                Current ring state.
            transitions: PoolingBatch
                Per-leaf arrays with leading axis ``B <= capacity``.

        Returns:
            PoolingBufferState
                Ring state with the batch written and ``size`` / ``ptr`` advanced.
        """
        n = transitions.reward.shape[0]
        idx = (state.ptr + jnp.arange(n)) % self.capacity
        return state._replace(
            observations=state.observations.at[idx].set(transitions.observations),
            designs=state.designs.at[idx].set(transitions.designs),
            mask=state.mask.at[idx].set(transitions.mask),
            next_mask=state.next_mask.at[idx].set(transitions.next_mask),
            reward=state.reward.at[idx].set(transitions.reward),
            terminal=state.terminal.at[idx].set(transitions.terminal),
            ptr=(state.ptr + n) % self.capacity,
            size=jnp.minimum(state.size + n, self.capacity),
        )

    def sample(self, state: PoolingBufferState, key: Array, batch_size: int) -> PoolingBatch:
        """Draw ``batch_size`` transitions uniformly with a device-resident gather.

        Args:
            state: PoolingBufferState
                Current ring state.
            key: Array
                Sampling key.
            batch_size: int
                Number of rows to draw.

        Returns:
            PoolingBatch
                Stacked transitions, all leaves with leading axis ``batch_size``.
        """
        idx = random.randint(key, (batch_size,), 0, state.size)
        return PoolingBatch(
            observations=state.observations[idx],
            designs=state.designs[idx],
            mask=state.mask[idx],
            next_mask=state.next_mask[idx],
            reward=state.reward[idx],
            terminal=state.terminal[idx],
        )


class BeliefBatch(NamedTuple):
    """A flat batch of belief-space transitions.

    Fields:
        belief: SMCBelief | KalmanBelief
            Belief at the current decision time. Each leaf has leading
            shape ``(B, ...)``.
        observation: Array
            Observation entering the current decision time, shape
            ``(B, obs_dim)``.
        design: Array
            Design chosen at the current decision time, shape
            ``(B, design_dim)``.
        reward: Array
            Per-step reward, shape ``(B,)``.
        next_belief: SMCBelief | KalmanBelief
            Belief after the env step, leaves with leading shape
            ``(B, ...)``.
        next_observation: Array
            Observation after the env step, shape ``(B, obs_dim)``.
        terminal: Array
            ``1.0`` if the episode terminates after this step, shape
            ``(B,)``.
    """

    belief: SMCBelief | KalmanBelief
    observation: Array
    design: Array
    reward: Array
    next_belief: SMCBelief | KalmanBelief
    next_observation: Array
    terminal: Array


class BeliefBufferState(NamedTuple):
    """Device-resident ring state of a ``BeliefBuffer``.

    Fields:
        belief: SMCBelief | KalmanBelief
            Current-time beliefs; each leaf has leading shape ``(capacity, ...)``.
        observation: Array
            Ring storage, shape ``(capacity, obs_dim)``.
        design: Array
            Ring storage, shape ``(capacity, design_dim)``.
        reward: Array
            Ring storage, shape ``(capacity,)``.
        next_belief: SMCBelief | KalmanBelief
            Post-step beliefs; leaves ``(capacity, ...)``.
        next_observation: Array
            Ring storage, shape ``(capacity, obs_dim)``.
        terminal: Array
            Terminal flags, shape ``(capacity,)``.
        size: Array
            Rows filled so far (scalar int32, capped at capacity).
        ptr: Array
            Next write position (scalar int32).
    """

    belief: SMCBelief | KalmanBelief
    observation: Array
    design: Array
    reward: Array
    next_belief: SMCBelief | KalmanBelief
    next_observation: Array
    terminal: Array
    size: Array
    ptr: Array


class BeliefBuffer:
    """Device-resident ring buffer over flat belief-space transitions with a functional state."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        design_dim: int,
        belief_template: SMCBelief | KalmanBelief,
    ):
        """Store the ring geometry and the belief template.

        Args:
            capacity: int
                Maximum number of transitions stored.
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            belief_template: SMCBelief | KalmanBelief
                A single belief with no leading batch axis (e.g. from
                ``dynamics.init_belief``); sizes the per-row belief storage,
                preserving leaf shapes and dtypes.
        """
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)
        self._belief_template = belief_template

    def init(self) -> BeliefBufferState:
        """Allocate an empty device-resident ring state.

        Returns:
            BeliefBufferState
                Zero-filled ring with ``size = ptr = 0``.
        """
        cap = self.capacity

        def _alloc(leaf):
            arr = jnp.asarray(leaf)
            return jnp.zeros((cap, *arr.shape), arr.dtype)

        return BeliefBufferState(
            belief=jax.tree.map(_alloc, self._belief_template),
            observation=jnp.zeros((cap, self.obs_dim)),
            design=jnp.zeros((cap, self.design_dim)),
            reward=jnp.zeros((cap,)),
            next_belief=jax.tree.map(_alloc, self._belief_template),
            next_observation=jnp.zeros((cap, self.obs_dim)),
            terminal=jnp.zeros((cap,)),
            size=jnp.zeros((), jnp.int32),
            ptr=jnp.zeros((), jnp.int32),
        )

    def ready(self, state: BeliefBufferState, min_transitions: int) -> Array:
        """Whether the ring holds at least ``min_transitions`` rows.

        Args:
            state: BeliefBufferState
                Current ring state.
            min_transitions: int
                Required transition count.

        Returns:
            Array
                Boolean scalar.
        """
        return state.size >= min_transitions

    def insert(self, state: BeliefBufferState, transitions: BeliefBatch) -> BeliefBufferState:
        """Write a batch of belief-space transitions at the wrapped positions.

        Args:
            state: BeliefBufferState
                Current ring state.
            transitions: BeliefBatch
                Per-leaf arrays with leading axis ``B <= capacity``.

        Returns:
            BeliefBufferState
                Ring state with the batch written and ``size`` / ``ptr`` advanced.
        """
        n = transitions.reward.shape[0]
        idx = (state.ptr + jnp.arange(n)) % self.capacity
        write = lambda buf, new: buf.at[idx].set(new)
        return state._replace(
            belief=jax.tree.map(write, state.belief, transitions.belief),
            observation=write(state.observation, transitions.observation),
            design=write(state.design, transitions.design),
            reward=write(state.reward, transitions.reward),
            next_belief=jax.tree.map(write, state.next_belief, transitions.next_belief),
            next_observation=write(state.next_observation, transitions.next_observation),
            terminal=write(state.terminal, transitions.terminal),
            ptr=(state.ptr + n) % self.capacity,
            size=jnp.minimum(state.size + n, self.capacity),
        )

    def sample(self, state: BeliefBufferState, key: Array, batch_size: int) -> BeliefBatch:
        """Draw ``batch_size`` transitions uniformly with a device-resident gather.

        Args:
            state: BeliefBufferState
                Current ring state.
            key: Array
                Sampling key.
            batch_size: int
                Number of rows to draw.

        Returns:
            BeliefBatch
                Stacked transitions, all leaves with leading axis ``batch_size``.
        """
        idx = random.randint(key, (batch_size,), 0, state.size)
        gather = lambda leaf: leaf[idx]
        return BeliefBatch(
            belief=jax.tree.map(gather, state.belief),
            observation=state.observation[idx],
            design=state.design[idx],
            reward=state.reward[idx],
            next_belief=jax.tree.map(gather, state.next_belief),
            next_observation=state.next_observation[idx],
            terminal=state.terminal[idx],
        )
