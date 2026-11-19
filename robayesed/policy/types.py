"""Policy-layer protocols: structural interfaces for design policies."""

from __future__ import annotations

from typing import Protocol
from typing import runtime_checkable

from jax import Array


@runtime_checkable
class PoolingPolicy(Protocol):
    r"""Permutation-invariant deep-set design policy"""

    @property
    def dim(self) -> int: ...

    def reset(self, batch_size: int) -> None: ...

    def encode(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array: ...

    def sample(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array]: ...

    def log_prob(
        self,
        next_design: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array: ...

    def sample_and_log_prob(
        self,
        rng_key: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array, Array, Array]: ...

    def mean(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[None, Array]: ...

    def entropy(self) -> Array: ...
