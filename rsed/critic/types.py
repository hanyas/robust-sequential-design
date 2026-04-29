"""Critic-layer protocols: structural interfaces for Q-critic ensembles."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jax import Array

from rsed.types import SMCBelief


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


@runtime_checkable
class SetCritic(Protocol):
    r"""Permutation-invariant deep-set Q-critic ensemble.

    Same hidden / evaluate signatures as ``RecurrentCritic`` — the
    difference is internal: ``pathwise_hidden`` is implemented as a
    causal cumulative sum over per-pair encodings rather than a
    recurrent scan.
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


@runtime_checkable
class BeliefCritic(Protocol):
    r"""Belief- and observation-conditioned Q-critic ensemble.

    ``pathwise_hidden`` consumes per-step beliefs and observations
    (rather than designs) and produces per-step hidden states for the
    ensemble heads.
    """

    num_heads: int
    alpha: float

    def pathwise_hidden(
        self,
        beliefs: SMCBelief,
        observations: Array,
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
