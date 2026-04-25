"""Critic-layer protocols: structural interfaces for Q-critic ensembles."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jax import Array


@runtime_checkable
class RecurrentCritic(Protocol):
    r"""Recurrent Q-critic ensemble with a shared history encoder.

    Produces per-step hidden states via ``pathwise_hidden`` and scores
    designs with an ensemble-axis head.
    """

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
