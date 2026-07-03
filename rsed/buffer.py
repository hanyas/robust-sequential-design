"""
Replay buffers for the rsac variants.

- ``EpisodeBuffer`` stores fixed-length episodes and samples R2D2-style
  sub-windows; consumed by the recurrent variant (and the MDP trainer).
- ``PooledBuffer`` stores flat transitions, each carrying the
  full padded history at the moment it was generated; consumed by the
  pooled variant. The encoder's ``mask`` selects current-state
  pairs and ``next_mask`` the next-state pairs (one extra valid pair).
- ``BeliefBuffer`` stores flat belief-space transitions; consumed by
  the belief variant.

Indexing convention for the pooled buffer (0-indexed decision time ``t``):
- ``observations[t]`` is the observation entering decision time ``t``.
- ``designs[t]`` is the design chosen at decision time ``t``.
- The encoder's pair at index ``k`` is
  ``(designs[k], observations[k + 1])``.
- For a transition recorded at decision time ``t`` (after the env step):
  ``mask[k] = 1`` iff ``k < t``; ``next_mask[k] = 1`` iff ``k < t + 1``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
from jax import Array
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


class EpisodeBuffer:
    """Fixed-capacity numpy ring buffer over fixed-length episodes."""

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
        window_length: int = 0,
        burn_in_length: int = 0,
    ):
        """Allocate the ring buffer and precompute the loss mask.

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
                L, size of the loss-contributing tail of each sample.
                Pass 0 or ``num_time_steps`` for full-episode mode.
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

        self._observations = np.zeros(
            (self.capacity, self.num_time_steps + 1, self.obs_dim),
            dtype=np.float32,
        )
        self._designs = np.zeros(
            (self.capacity, self.num_time_steps + 1, self.design_dim),
            dtype=np.float32,
        )
        self._rewards = np.zeros((self.capacity, self.num_time_steps), dtype=np.float32)

        self._loss_mask = np.concatenate(
            [
                np.zeros((W,), dtype=np.float32),
                np.ones((L,), dtype=np.float32),
            ],
            axis=0,
        )

        self._size = 0
        self._ptr = 0

    def __len__(self) -> int:
        return self._size

    def ready(self, min_episodes: int) -> bool:
        """Check whether the buffer holds at least ``min_episodes`` episodes.

        Args:
            min_episodes: int
                Required number of stored episodes.

        Returns:
            bool
                True if the buffer has enough episodes to sample from.
        """
        return self._size >= int(min_episodes)

    def push(self, episodes: dict) -> None:
        """Insert a batch of parallel episodes.

        Internally the design track is stored shifted by one slot with a
        zero design at index 0, so that windowed samples always carry
        the design preceding each observation — the pair layout the
        history encoders consume.

        Args:
            episodes: dict
                ``observations`` of shape (N, T+1, obs_dim),
                ``designs`` of shape (N, T, design_dim) where
                ``designs[:, t]`` is the design chosen at decision time
                ``t``, and ``rewards`` of shape (N, T).
        """
        obs = np.asarray(episodes["observations"], dtype=np.float32)
        des = np.asarray(episodes["designs"], dtype=np.float32)
        rew = np.asarray(episodes["rewards"], dtype=np.float32)
        n = obs.shape[0]

        for i in range(n):
            j = self._ptr
            self._observations[j] = obs[i]
            self._designs[j, 0] = 0.0
            self._designs[j, 1:] = des[i]
            self._rewards[j] = rew[i]
            self._ptr = (self._ptr + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> EpisodeBatch:
        """Draw ``batch_size`` windows in time-major layout.

        Args:
            batch_size: int
                Number of windows to draw (N).
            rng: np.random.Generator
                Source of randomness for episode and start indices.

        Returns:
            EpisodeBatch
                Time-major windows with observations, designs, rewards, the
                loss mask, and the continuation indicator attached.
        """
        ep_idx = rng.integers(0, self._size, size=batch_size)
        starts = rng.integers(0, self.max_start + 1, size=batch_size)

        total = self.total_window
        obs_time = starts[:, None] + np.arange(total + 1)[None, :]  # (N, total+1)
        rew_time = starts[:, None] + np.arange(total)[None, :]  # (N, total)
        ep_col = ep_idx[:, None]

        obs = self._observations[ep_col, obs_time]  # (N, total+1, obs_dim)
        des = self._designs[ep_col, obs_time]  # (N, total+1, design_dim)
        rew = self._rewards[ep_col, rew_time]  # (N, total)

        # Time-major: (total+1, N, ...) / (total, N, ...)
        obs_tm = np.transpose(obs, (1, 0, 2))
        des_tm = np.transpose(des, (1, 0, 2))
        rew_tm = np.transpose(rew, (1, 0))

        mask_tm = np.broadcast_to(self._loss_mask[:, None], (total, batch_size))

        # continuation[t, n] = 0 at the episode's terminal transition (starts[n] + t + 1 == num_time_steps),
        # else 1. Zeros out the V-bootstrap in compute_targets when the window includes the episode end.
        t_col = np.arange(total, dtype=np.int64)[:, None]  # (total, 1)
        s_row = starts.astype(np.int64)[None, :]  # (1, N)
        continuation = (s_row + t_col + 1 < self.num_time_steps).astype(np.float32)

        return EpisodeBatch(
            observations=jnp.asarray(obs_tm),
            designs=jnp.asarray(des_tm),
            rewards=jnp.asarray(rew_tm),
            loss_mask=jnp.asarray(mask_tm),
            continuation=jnp.asarray(continuation),
        )


class PooledBatch(NamedTuple):
    """A flat batch of transitions with per-row trajectory and masks.

    The action chosen at the current step is not stored explicitly — it is
    the design at slot ``next_mask - mask`` (a one-hot indicator of the
    just-filled position) and can be recovered from ``designs`` when
    needed at the loss callsite.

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


class PooledBuffer:
    """Fixed-capacity numpy ring buffer over flat transitions."""

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        capacity: int,
        num_time_steps: int,
    ):
        """Allocate the per-leaf storage.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            capacity: int
                Maximum number of transitions stored.
            num_time_steps: int
                Episode horizon ``T`` (used to size the per-row caches).
        """
        self.capacity = int(capacity)
        self.num_time_steps = int(num_time_steps)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)

        self._observations = np.zeros(
            (self.capacity, self.num_time_steps + 1, self.obs_dim),
            dtype=np.float32,
        )
        self._designs = np.zeros(
            (self.capacity, self.num_time_steps, self.design_dim),
            dtype=np.float32,
        )
        self._mask = np.zeros((self.capacity, self.num_time_steps), dtype=np.float32)
        self._next_mask = np.zeros((self.capacity, self.num_time_steps), dtype=np.float32)
        self._reward = np.zeros((self.capacity,), dtype=np.float32)
        self._terminal = np.zeros((self.capacity,), dtype=np.float32)

        self._size = 0
        self._ptr = 0

    def __len__(self) -> int:
        return self._size

    def ready(self, min_transitions: int) -> bool:
        """Whether the buffer holds at least ``min_transitions`` rows.

        Args:
            min_transitions: int
                Required transition count.

        Returns:
            bool
                True if the buffer has enough transitions to sample from.
        """
        return self._size >= int(min_transitions)

    def push(self, transitions: PooledBatch) -> None:
        """Insert a batch of transitions in ring order.

        Args:
            transitions: PooledBatch
                Per-leaf arrays with leading axis ``B``. All leaves must
                share the same leading size.
        """
        obs = np.asarray(transitions.observations, dtype=np.float32)
        des = np.asarray(transitions.designs, dtype=np.float32)
        mask = np.asarray(transitions.mask, dtype=np.float32)
        next_mask = np.asarray(transitions.next_mask, dtype=np.float32)
        rew = np.asarray(transitions.reward, dtype=np.float32)
        term = np.asarray(transitions.terminal, dtype=np.float32)
        n = obs.shape[0]

        for i in range(n):
            j = self._ptr
            self._observations[j] = obs[i]
            self._designs[j] = des[i]
            self._mask[j] = mask[i]
            self._next_mask[j] = next_mask[i]
            self._reward[j] = rew[i]
            self._terminal[j] = term[i]
            self._ptr = (self._ptr + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> PooledBatch:
        """Draw ``batch_size`` transitions uniformly at random.

        Args:
            batch_size: int
                Number of rows to draw.
            rng: np.random.Generator
                Source of randomness.

        Returns:
            PooledBatch
                Stacked transitions, all leaves with leading axis
                ``batch_size``.
        """
        idx = rng.integers(0, self._size, size=batch_size)
        return PooledBatch(
            observations=jnp.asarray(self._observations[idx]),
            designs=jnp.asarray(self._designs[idx]),
            mask=jnp.asarray(self._mask[idx]),
            next_mask=jnp.asarray(self._next_mask[idx]),
            reward=jnp.asarray(self._reward[idx]),
            terminal=jnp.asarray(self._terminal[idx]),
        )


class BeliefBatch(NamedTuple):
    """A flat batch of belief-space transitions.

    Each row is a single ``(belief, observation, design, reward,
    next_belief, next_observation, terminal)`` tuple. Used by the
    belief-conditioned RSAC variant where the network forward sees only
    one decision time at a time, with no history dimension.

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


class BeliefBuffer:
    """Fixed-capacity numpy ring buffer over flat belief-space transitions.

    Mirrors ``PooledBuffer``'s API (``ready`` / ``push`` / ``sample``)
    plus tree-mapped allocation for the per-row belief leaves, copied
    from the legacy ``BeliefEpisodeReplayBuffer``.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        design_dim: int,
        belief_template: SMCBelief | KalmanBelief,
    ):
        """Allocate the per-leaf storage.

        Args:
            capacity: int
                Maximum number of transitions stored.
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            belief_template: SMCBelief | KalmanBelief
                A single belief instance with no leading batch axis (e.g.
                produced by ``dynamics.init_belief`` for one episode).
                Used to size the per-row belief storage; leaves' shapes
                and dtypes are preserved.
        """
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.design_dim = int(design_dim)

        self._observation = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self._design = np.zeros((self.capacity, self.design_dim), dtype=np.float32)
        self._reward = np.zeros((self.capacity,), dtype=np.float32)
        self._next_observation = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self._terminal = np.zeros((self.capacity,), dtype=np.float32)

        def _alloc(leaf):
            arr = np.asarray(leaf)
            return np.zeros((self.capacity, *arr.shape), dtype=arr.dtype)

        self._belief = jax.tree.map(_alloc, belief_template)
        self._next_belief = jax.tree.map(_alloc, belief_template)

        self._size = 0
        self._ptr = 0

    def __len__(self) -> int:
        return self._size

    def ready(self, min_transitions: int) -> bool:
        """Whether the buffer holds at least ``min_transitions`` rows.

        Args:
            min_transitions: int
                Required transition count.

        Returns:
            bool
                True if the buffer has enough transitions to sample from.
        """
        return self._size >= int(min_transitions)

    def push(self, transitions: BeliefBatch) -> None:
        """Insert a batch of transitions in ring order.

        Args:
            transitions: BeliefBatch
                Per-leaf arrays with leading axis ``B``. All leaves must
                share the same leading size.
        """
        obs = np.asarray(transitions.observation, dtype=np.float32)
        des = np.asarray(transitions.design, dtype=np.float32)
        rew = np.asarray(transitions.reward, dtype=np.float32)
        next_obs = np.asarray(transitions.next_observation, dtype=np.float32)
        term = np.asarray(transitions.terminal, dtype=np.float32)

        belief_leaves_src = [np.asarray(leaf) for leaf in transitions.belief]
        next_belief_leaves_src = [np.asarray(leaf) for leaf in transitions.next_belief]
        belief_leaves_buf = list(self._belief)
        next_belief_leaves_buf = list(self._next_belief)

        n = obs.shape[0]
        for i in range(n):
            j = self._ptr
            self._observation[j] = obs[i]
            self._design[j] = des[i]
            self._reward[j] = rew[i]
            self._next_observation[j] = next_obs[i]
            self._terminal[j] = term[i]
            for buf_leaf, src_leaf in zip(belief_leaves_buf, belief_leaves_src):
                buf_leaf[j] = src_leaf[i]
            for buf_leaf, src_leaf in zip(next_belief_leaves_buf, next_belief_leaves_src):
                buf_leaf[j] = src_leaf[i]
            self._ptr = (self._ptr + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> BeliefBatch:
        """Draw ``batch_size`` transitions uniformly at random.

        Args:
            batch_size: int
                Number of rows to draw.
            rng: np.random.Generator
                Source of randomness.

        Returns:
            BeliefBatch
                Stacked transitions, all leaves with leading axis
                ``batch_size``.
        """
        idx = rng.integers(0, self._size, size=batch_size)

        def _gather(leaf: np.ndarray) -> Array:
            return jnp.asarray(leaf[idx])

        belief_b = jax.tree.map(_gather, self._belief)
        next_belief_b = jax.tree.map(_gather, self._next_belief)

        return BeliefBatch(
            belief=belief_b,
            observation=jnp.asarray(self._observation[idx]),
            design=jnp.asarray(self._design[idx]),
            reward=jnp.asarray(self._reward[idx]),
            next_belief=next_belief_b,
            next_observation=jnp.asarray(self._next_observation[idx]),
            terminal=jnp.asarray(self._terminal[idx]),
        )
