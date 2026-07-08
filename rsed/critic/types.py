"""Critic-layer protocols: structural interfaces for Q-critic ensembles."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jax import Array


@runtime_checkable
class RecurrentCritic(Protocol):
    r"""Recurrent Q-critic ensemble with a shared history encoder."""

    num_heads: int

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...

    def evaluate_ensemble(
        self,
        hidden: Array,
        design: Array,
    ) -> Array: ...

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array: ...


@runtime_checkable
class PoolingCritic(Protocol):
    r"""Permutation-invariant deep-set Q-critic ensemble."""

    num_heads: int

    def evaluate_ensemble(
        self,
        hidden: Array,
        design: Array,
    ) -> Array: ...

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array: ...


@runtime_checkable
class SetCritic(Protocol):
    r"""Belief- and observation-conditioned Q-critic ensemble."""

    num_heads: int

    def evaluate_ensemble(
        self,
        hidden: Array,
        design: Array,
    ) -> Array: ...

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array: ...
