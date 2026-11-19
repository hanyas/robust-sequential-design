"""Policy-layer protocols: structural interfaces for design policies."""

from __future__ import annotations

from typing import Protocol
from typing import runtime_checkable

from jax import Array


@runtime_checkable
class PoolingPolicy(Protocol):
    """Permutation-invariant deep-set design policy."""

    @property
    def dim(self) -> int:
        """Design dimensionality."""
        ...

    def reset(self, batch_size: int) -> None:
        """Return the initial per-sequence policy state (``None`` for pooled policies)."""
        ...

    def encode(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Encode the cached history into the decoder input."""
        ...

    def sample(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array]:
        """Sample a design; returns ``(None, sampled_design, mean_design)``."""
        ...

    def log_prob(
        self,
        next_design: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array:
        """Log-probability of ``next_design`` given the cached history."""
        ...

    def sample_and_log_prob(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array, Array]:
        """Sample a design; returns ``(None, sampled_design, log_prob, mean_design)``."""
        ...

    def mean(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array]:
        """Deterministic mean design; returns ``(None, mean_design)``."""
        ...

    def entropy(self) -> Array:
        """Entropy of the base Gaussian at a zero decoder input."""
        ...
