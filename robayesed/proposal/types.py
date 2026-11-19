"""Shared proposal interfaces."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod

from distrax import Bijector
from flax import nnx
from jax import Array


class ParameterProposal(nnx.Module, ABC):
    """Abstract NNX module for history-conditioned parameter proposals."""

    @property
    @abstractmethod
    def bijector(self) -> Bijector | None:
        """Optional map from unconstrained parameters to theta."""
        ...

    @abstractmethod
    def log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Score theta under the proposal conditioned on one masked history."""
        ...

    @abstractmethod
    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[Array, Array]:
        """Sample theta from the proposal conditioned on one masked history, with log-probabilities."""
        ...

    @abstractmethod
    def prefix_log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Score theta under the proposal conditioned on every history prefix."""
        ...
