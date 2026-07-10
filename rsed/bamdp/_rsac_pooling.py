"""Pooled-history state representation for risk-sensitive SAC on the BA-MDP."""

from __future__ import annotations

from typing import Any

from jax import Array
import jax.numpy as jnp

from rsed.buffer import ReplayBuffer
from rsed.buffer import ReplayBufferState
from rsed.buffer import StepBatch
from rsed.policy import GaussPoolingPolicy
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import Cache


def step_mask(time_index: Array, num_time_steps: int) -> Array:
    """Prefix mask with ``time_index`` valid steps.

    Args:
        time_index: Array
            Number of completed transitions, scalar or shape ``(B,)``.
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        Array
            Binary mask of shape ``(..., num_time_steps)``.
    """
    return (jnp.arange(num_time_steps) < jnp.asarray(time_index)[..., None]).astype(jnp.float32)


class PoolingRepresentation:
    """Nets pool the masked (observation, design) history cache.

    Masks are derived from each row's decision time; the replay buffer
    stores episodes once, with no per-transition cache copies.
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
        if window_length != 0 or burn_in_length != 0:
            raise ValueError("window_length / burn_in_length are only supported by the recurrent-history variant.")
        return ReplayBuffer(
            obs_dim=dynamics.obs_dim,
            design_dim=dynamics.design_dim,
            capacity=capacity,
            num_time_steps=num_time_steps,
        )

    @staticmethod
    def init_carry(policy: GaussPoolingPolicy, num_sim_envs: int) -> None:
        return None

    @staticmethod
    def act(
        rng_key: Array,
        policy: GaussPoolingPolicy,
        carry: None,
        cache: Cache,
        belief: Belief,
        time_index: Array,
        stochastic: bool,
    ) -> tuple[None, Array]:
        num_sim_envs, num_time_steps = cache.designs.shape[0], cache.designs.shape[1]
        mask = jnp.broadcast_to(step_mask(time_index, num_time_steps), (num_sim_envs, num_time_steps))
        _, design_sample, design_mean = policy.sample(
            rng_key=rng_key,
            observations=cache.observations,
            designs=cache.designs,
            mask=mask,
        )
        return None, jnp.where(stochastic, design_sample, design_mean)

    @staticmethod
    def encode_state(net: Any, batch: StepBatch) -> Array:
        mask = step_mask(batch.time_index, batch.designs.shape[-2])
        return net.encode(observations=batch.observations, designs=batch.designs, mask=mask)

    @staticmethod
    def encode_next_state(net: Any, batch: StepBatch) -> Array:
        mask = step_mask(batch.time_index + 1, batch.designs.shape[-2])
        return net.encode(observations=batch.observations, designs=batch.designs, mask=mask)

    @staticmethod
    def sample(buffer: ReplayBuffer, state: ReplayBufferState, rng_key: Array, batch_size: int) -> StepBatch:
        return buffer.sample_steps(state, rng_key, batch_size)
