"""Control task: quadratic goal tracking with design regularisation."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class ControlTask(NamedTuple):
    goal: Array = jnp.array([jnp.pi, 0.0])
    goal_cost: Array = jnp.array([1.0, 0.1])
    design_cost: Array = jnp.array([1e-3])

    def _wrap_angle(self, q: Array) -> Array:
        return q % (2.0 * jnp.pi)

    @partial(jnp.vectorize, signature="(o),(d)->()", excluded={0})
    def reward_fn(self, obs: Array, design: Array) -> Array:
        q, dq = obs
        x = jnp.array([self._wrap_angle(q), dq])
        goal_penalty = jnp.sum(self.goal_cost * jnp.square(x - self.goal))
        design_penalty = jnp.sum(self.design_cost * jnp.square(design))
        return -0.5 * (goal_penalty + design_penalty)
