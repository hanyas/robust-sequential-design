"""Belief-conditioned state representation for risk-sensitive SAC on the BA-MDP."""

from __future__ import annotations

from typing import Any

from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.buffer import BeliefStepBatch
from rsed.buffer import ReplayBuffer
from rsed.buffer import ReplayBufferState
from rsed.policy import GaussSetPolicy
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import Cache


class BeliefRepresentation:
    """Nets consume the explicit belief particle cloud plus the current observation.

    The replay buffer persists per-step beliefs because both the critic
    and the policy encode them at update time.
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
            belief_template=dynamics.init_belief(random.PRNGKey(0)),
        )

    @staticmethod
    def init_carry(policy: GaussSetPolicy, num_sim_envs: int) -> None:
        return None

    @staticmethod
    def act(
        rng_key: Array,
        policy: GaussSetPolicy,
        carry: None,
        cache: Cache,
        belief: Belief,
        time_index: Array,
        stochastic: bool,
    ) -> tuple[None, Array]:
        observation = cache.observations[:, time_index]
        _, design_sample, design_mean = policy.sample(rng_key=rng_key, belief=belief, observation=observation)
        return None, jnp.where(stochastic, design_sample, design_mean)

    @staticmethod
    def encode_state(net: Any, batch: BeliefStepBatch) -> Array:
        return net.encode(batch.belief, batch.observation)

    @staticmethod
    def encode_next_state(net: Any, batch: BeliefStepBatch) -> Array:
        return net.encode(batch.next_belief, batch.next_observation)

    @staticmethod
    def sample(buffer: ReplayBuffer, state: ReplayBufferState, rng_key: Array, batch_size: int) -> BeliefStepBatch:
        return buffer.sample_belief_steps(state, rng_key, batch_size)
