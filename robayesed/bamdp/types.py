"""BAMDP-side types: the RSAC learner states."""

from __future__ import annotations

from typing import Generic
from typing import NamedTuple
from typing import TypeVar

import jax.numpy as jnp
from flax import nnx
from jax import Array

from robayesed.critic import Critic
from robayesed.inference.types import TrainableKernel
from robayesed.policy import Policy

PolicyT = TypeVar("PolicyT", bound=Policy)
CriticT = TypeVar("CriticT", bound=Critic)


class EntropyMult(nnx.Module):
    """Learnable scalar SAC entropy multiplier, log-parameterised."""

    def __init__(self, init_value: float | Array = 1.0):
        """Store the log of the initial multiplier.

        Args:
            init_value: float | Array
                Positive initial multiplier.
        """
        self.log_value = nnx.Param(jnp.asarray(jnp.log(init_value), dtype=jnp.float32))

    @property
    def value(self) -> Array:
        """Current multiplier, the exponential of ``log_value``."""
        return jnp.exp(self.log_value[...])


class PolicyState(NamedTuple, Generic[PolicyT]):
    """Policy learner state.

    Attributes:
        module: Policy
            Online policy, mutated in place.
        optimizer: nnx.Optimizer
            Adam optimizer over the policy's Params.
    """

    module: PolicyT
    optimizer: nnx.Optimizer


class CriticState(NamedTuple, Generic[CriticT]):
    """Critic learner state.

    Attributes:
        module: Critic
            Online critic ensemble, mutated in place.
        target: Critic
            Polyak-averaged target ensemble.
        optimizer: nnx.Optimizer
            Adam optimizer over the online ensemble's Params.
        polyak_step: float
            The target ensemble's soft-update step.
    """

    module: CriticT
    target: CriticT
    optimizer: nnx.Optimizer
    polyak_step: float


class EntropyState(NamedTuple):
    """Entropy-multiplier learner state (SAC v2 dual).

    Attributes:
        module: EntropyMult
            Log-parameterised multiplier, mutated in place.
        optimizer: nnx.Optimizer | None
            Dual optimizer; ``None`` uses a fixed or scheduled multiplier.
        target: Array
            Target design log-probability (scalar), decayed per epoch.
    """

    module: EntropyMult
    optimizer: nnx.Optimizer | None
    target: Array


class ProposalState(NamedTuple):
    """Trainable belief-kernel proposal learner state.

    Attributes:
        kernel: TrainableKernel
            The trainable belief kernel; its ``module`` (the learned
            proposal) is fitted in place, and its concrete type selects
            the M-step inside ``update_proposal``.
        optimizer: nnx.Optimizer
            Adam optimizer over the proposal's Params.
    """

    kernel: TrainableKernel
    optimizer: nnx.Optimizer
