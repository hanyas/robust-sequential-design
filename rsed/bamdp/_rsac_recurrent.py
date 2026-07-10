"""Recurrent-history state representation for risk-sensitive SAC on the BA-MDP."""

from __future__ import annotations

from typing import Any

from jax import Array
import jax.numpy as jnp

from rsed.buffer import EpisodeBatch
from rsed.buffer import ReplayBuffer
from rsed.buffer import ReplayBufferState
from rsed.policy import GaussRecurrentPolicy
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import Cache


class RecurrentRepresentation:
    """Nets summarize the (observation, design) history with a GRU.

    The only variant with R2D2-style windowed sampling: ``encode_state``
    runs one pathwise sweep over the window and slices the all-prefix
    hiddens into current (``[:-1]``) and next (``[1:]``) states.
    """

    @staticmethod
    def init_buffer(
        dynamics: BeliefDynamics,
        *,
        num_time_steps: int,
        capacity: int,
        window_length: int,
        burn_in_length: int,
    ) -> ReplayBuffer:
        return ReplayBuffer(
            obs_dim=dynamics.obs_dim,
            design_dim=dynamics.design_dim,
            capacity=capacity,
            num_time_steps=num_time_steps,
            window_length=window_length,
            burn_in_length=burn_in_length,
        )

    @staticmethod
    def init_carry(policy: GaussRecurrentPolicy, num_sim_envs: int) -> list[Array]:
        return policy.reset(num_sim_envs)

    @staticmethod
    def act(
        rng_key: Array,
        policy: GaussRecurrentPolicy,
        carry: list[Array],
        cache: Cache,
        belief: Belief,
        time_index: Array,
        stochastic: bool,
    ) -> tuple[list[Array], Array]:
        observation = cache.observations[:, time_index]
        # At time_index = 0 this wraps to the cache's still-zero last column.
        prev_design = cache.designs[:, time_index - 1]
        next_carry, design_sample, design_mean = policy.sample(
            rng_key=rng_key,
            carry=carry,
            observation=observation,
            design=prev_design,
        )
        return next_carry, jnp.where(stochastic, design_sample, design_mean)

    @staticmethod
    def encode_state(net: Any, batch: EpisodeBatch) -> Array:
        return net.encode_pathwise(batch.observations, batch.designs)[:-1]

    @staticmethod
    def encode_next_state(net: Any, batch: EpisodeBatch) -> Array:
        return net.encode_pathwise(batch.observations, batch.designs)[1:]

    @staticmethod
    def sample(buffer: ReplayBuffer, state: ReplayBufferState, rng_key: Array, batch_size: int) -> EpisodeBatch:
        return buffer.sample_windows(state, rng_key, batch_size)
