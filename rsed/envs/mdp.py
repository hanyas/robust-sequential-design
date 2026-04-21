"""Markov decision process env: model + task + fixed theta."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from rsed.types import Likelihood, PRNGKey, Task


class MDP(NamedTuple):
    model: Likelihood
    task: Task
    theta: Array
    init_obs: Array
    num_time_steps: int

    @property
    def obs_dim(self) -> int:
        return self.model.obs_dim

    @property
    def design_dim(self) -> int:
        return self.model.design_dim

    @partial(jnp.vectorize, signature="(k),(o),(d)->(o)", excluded={0})
    def dynamics_fn(self, rng_key: PRNGKey, obs: Array, design: Array) -> Array:
        return self.model.sample(rng_key, self.theta, obs, design)

    @partial(jnp.vectorize, signature="(o),(d)->()", excluded={0})
    def reward_fn(self, obs: Array, design: Array) -> Array:
        return self.task.reward_fn(obs, design)


def create_linear_mdp(theta: Array, num_time_steps: int = 100) -> MDP:
    from rsed.envs.models.linear import LinearGaussianLikelihood
    from rsed.envs.tasks.control import ControlTask

    return MDP(
        model=LinearGaussianLikelihood(),
        task=ControlTask(),
        theta=theta,
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )
