"""Environment containers: observation normalizer, state-space model, and BAMDP bundles."""

from __future__ import annotations

from typing import Generic
from typing import NamedTuple
from typing import TypeVar

import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax.typing import ArrayLike

from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.types import BeliefDynamics
from robayesed.types import BeliefT
from robayesed.types import Likelihood
from robayesed.types import Prior

LikelihoodT = TypeVar("LikelihoodT", bound=Likelihood)
PriorT = TypeVar("PriorT", bound=Prior)


class Normalizer(nnx.Module):
    """Constant per-dim affine layer mapping ``[low, high] -> [-1, 1]``."""

    def __init__(self, low: ArrayLike, high: ArrayLike):
        """Store the center and half-span of the input range.

        Args:
            low: ArrayLike
                Per-dimension lower bound, mapped to -1.
            high: ArrayLike
                Per-dimension upper bound, mapped to 1.
        """
        low = jnp.asarray(low)
        high = jnp.asarray(high)
        self.center = nnx.data(0.5 * (low + high))
        self.half_span = nnx.data(0.5 * (high - low))

    def __call__(self, x: Array) -> Array:
        """Map ``x`` from ``[low, high]`` to ``[-1, 1]``."""
        return (x - self.center) / self.half_span

    def inverse(self, y: Array) -> Array:
        """Map normalised values back to the original range.

        Args:
            y: Array
                Values in ``[-1, 1]``.

        Returns:
            Array
                Values in ``[low, high]``.
        """
        return self.center + y * self.half_span


class SSM(NamedTuple, Generic[LikelihoodT, PriorT]):
    """State-space model: observation likelihood + prior over its parameters.

    Attributes:
        likelihood: LikelihoodT
            Observation likelihood.
        prior: PriorT
            Prior over the likelihood parameters.
        normalizer: Normalizer | None
            Observation normalizer applied by policy tokenizers; ``None`` disables rescaling.
    """

    likelihood: LikelihoodT
    prior: PriorT
    normalizer: Normalizer | None = None

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        return self.likelihood.param_dim


class BAMDP(NamedTuple, Generic[BeliefT]):
    """Belief-augmented MDP: belief-conditioned dynamics, whose ``reward`` gives the robust information gain.

    Attributes:
        dynamics: BeliefDynamics[BeliefT]
            Belief-conditioned transition, belief update and reward under one objective.
        normalizer: Normalizer | None
            Observation normalizer applied by policy tokenizers; ``None`` disables rescaling.
    """

    dynamics: BeliefDynamics[BeliefT]
    normalizer: Normalizer | None = None

    def with_objective(self, objective: Objective) -> BAMDP[BeliefT]:
        """Select Sibson or Arimoto for both inference and the information reward.

        Args:
            objective: Objective
                Information objective, ``"sibson"`` or ``"arimoto"``.

        Returns:
            BAMDP[BeliefT]
                Same model and normalizer with the objective applied.
        """
        return self._replace(dynamics=self.dynamics._replace(objective=validate_objective(objective)))

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        return self.dynamics.obs_dim

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        return self.dynamics.design_dim

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        return self.dynamics.param_dim
