"""Env containers: thin config bundles for SSM, MDP, and BAMDP."""

from __future__ import annotations

from typing import Generic
from typing import NamedTuple
from typing import TypeVar

import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax.typing import ArrayLike

from robayesed.objectives import Objective
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics
from robayesed.types import BeliefT
from robayesed.types import Dynamics
from robayesed.types import Likelihood
from robayesed.types import MDPReward
from robayesed.types import Prior

LikelihoodT = TypeVar("LikelihoodT", bound=Likelihood)
PriorT = TypeVar("PriorT", bound=Prior)


class Normalizer(nnx.Module):
    """Constant per-dim affine layer mapping ``[low, high] -> [-1, 1]``."""

    def __init__(self, low: ArrayLike, high: ArrayLike):
        low = jnp.asarray(low)
        high = jnp.asarray(high)
        self.center = nnx.data(0.5 * (low + high))
        self.half_span = nnx.data(0.5 * (high - low))

    def __call__(self, x: Array) -> Array:
        return (x - self.center) / self.half_span

    def inverse(self, y: Array) -> Array:
        return self.center + y * self.half_span


class SSM(NamedTuple, Generic[LikelihoodT, PriorT]):
    """State-space model: observation likelihood + prior over its parameters."""

    likelihood: LikelihoodT
    prior: PriorT
    normalizer: Normalizer | None = None

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        return self.likelihood.param_dim


class MDP(NamedTuple):
    """Markov decision process: sample-able dynamics + reward."""

    dynamics: Dynamics
    reward_fn: MDPReward

    @property
    def obs_dim(self) -> int:
        return self.dynamics.obs_dim

    @property
    def design_dim(self) -> int:
        return self.dynamics.design_dim


class BAMDP(NamedTuple, Generic[BeliefT]):
    """Belief-augmented MDP: belief-conditioned dynamics + robust reward."""

    dynamics: BeliefDynamics[BeliefT]
    reward_fn: BAMDPReward[BeliefT]
    normalizer: Normalizer | None = None

    def with_objective(self, objective: Objective) -> BAMDP[BeliefT]:
        """Select Sibson or Arimoto jointly for inference and information rewards.

        Works with any built-in model factory. Alpha remains a rollout/training
        argument; it also sets the initial tilted belief for Arimoto.
        """
        from robayesed.envs.factories import _assemble_information_bamdp

        return _assemble_information_bamdp(self.dynamics, self.normalizer, objective=objective)

    @property
    def obs_dim(self) -> int:
        return self.dynamics.obs_dim

    @property
    def design_dim(self) -> int:
        return self.dynamics.design_dim

    @property
    def param_dim(self) -> int:
        return self.dynamics.param_dim
