"""Critic-layer protocols: structural interfaces for Q-critic ensembles."""

from __future__ import annotations

from typing import Protocol
from typing import runtime_checkable

from jax import Array


@runtime_checkable
class PoolingCritic(Protocol):
    r"""Permutation-invariant deep-set Q-critic ensemble."""

    num_heads: int

    def evaluate(
        self,
        hidden: Array,
        design: Array,
    ) -> Array: ...

    def evaluate_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array: ...
