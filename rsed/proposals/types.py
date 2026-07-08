"""Shared proposal interfaces."""

from __future__ import annotations

from typing import Protocol

from jax import Array


class ParameterProposal(Protocol):
    """Minimal API for history-conditioned proposals."""

    def log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array: ...

    def sample_and_log_prob(
        self,
        rng_key: Array,
        num_samples: int,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> tuple[Array, Array]: ...

    def prefix_log_prob(
        self,
        theta: Array,
        observations: Array,
        designs: Array,
    ) -> Array: ...
