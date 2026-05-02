"""Critic-layer protocols: structural interfaces for Q-critic ensembles."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jax import Array


@runtime_checkable
class RecurrentHistoryCritic(Protocol):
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
class PooledHistoryCritic(Protocol):
    r"""Permutation-invariant deep-set Q-critic ensemble.

    Same evaluate signatures as ``RecurrentHistoryCritic``; hidden states are
    produced externally as masked sum-pools over per-pair encodings.
    """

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
class BeliefCritic(Protocol):
    r"""Belief- and observation-conditioned Q-critic ensemble.

    Hidden states are produced pointwise from a belief cloud and the
    current observation; the ensemble heads then score designs against
    that hidden state.
    """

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
