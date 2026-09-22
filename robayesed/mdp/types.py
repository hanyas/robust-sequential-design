"""MDP-side types: the RSAC learner states."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from flax import nnx
from jax import Array

from robayesed.critic.recurrent import RecurrentCriticEnsemble
from robayesed.policy.recurrent import GaussRecurrentPolicy


class EntropyMult(nnx.Module):
    """Learnable scalar SAC entropy multiplier, log-parameterised."""

    def __init__(self, init_value: float | Array = 1.0):
        self.log_value = nnx.Param(jnp.asarray(jnp.log(init_value), dtype=jnp.float32))

    @property
    def value(self) -> Array:
        return jnp.exp(self.log_value[...])


class PolicyState(NamedTuple):
    """Policy learner state.

    Fields:
        module: Policy
            Online policy, mutated in place.
        optimizer: nnx.Optimizer
            Adam optimizer over the policy's Params.
    """

    module: GaussRecurrentPolicy
    optimizer: nnx.Optimizer


class CriticState(NamedTuple):
    """Critic learner state.

    Fields:
        module: Critic
            Online critic ensemble, mutated in place.
        target: Critic
            Polyak-averaged target ensemble.
        optimizer: nnx.Optimizer
            Adam optimizer over the online ensemble's Params.
        polyak_step: float
            The target ensemble's soft-update step.
    """

    module: RecurrentCriticEnsemble
    target: RecurrentCriticEnsemble
    optimizer: nnx.Optimizer
    polyak_step: float


class EntropyState(NamedTuple):
    """Entropy-multiplier learner state (SAC v2 dual).

    Fields:
        module: EntropyMult
            Log-parameterised multiplier, mutated in place.
        optimizer: nnx.Optimizer | None
            Dual optimizer; ``None`` keeps the multiplier fixed.
        target: Array
            Target design log-probability (scalar), decayed per epoch.
    """

    module: EntropyMult
    optimizer: nnx.Optimizer | None
    target: Array
