"""Policy-layer protocols: structural interfaces for design policies."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from jax import Array

from rsed.types import PRNGKey
from rsed.types import SMCBelief


@runtime_checkable
class RecurrentHistoryPolicy(Protocol):
    r"""Recurrent design policy $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, h_{t-1})$."""

    dim: int

    def reset(self, batch_size: int) -> Any: ...

    def encode(
        self,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...

    def sample(
        self,
        rng_key: PRNGKey,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array, Array]: ...

    def log_prob(
        self,
        next_design: Array,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> Array: ...

    def carry_and_log_prob(
        self,
        next_design: Array,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array, Array, Array]: ...

    def mean(
        self,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def entropy(self) -> Array: ...

    def pathwise_log_prob(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...


@runtime_checkable
class PooledHistoryPolicy(Protocol):
    r"""Permutation-invariant deep-set design policy"""

    dim: int

    def reset(self, batch_size: int) -> None: ...

    def encode(
        self,
        observations: Array,
        designs: Array,
        mask: Array,
    ) -> Array: ...

    def sample(
        self,
        rng_key: PRNGKey,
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
        rng_key: PRNGKey,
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


@runtime_checkable
class BeliefPolicy(Protocol):
    r"""Belief-conditioned design policy $\pi_\phi(\xi_t \mid b_t, x_t)$."""

    dim: int

    def reset(self, batch_size: int) -> Any: ...

    def sample(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array]: ...

    def log_prob(
        self,
        design: Array,
        belief: SMCBelief,
        observation: Array,
    ) -> Array: ...

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array, Array]: ...

    def mean(
        self,
        belief: SMCBelief,
        observation: Array,
    ) -> Array: ...

    def entropy(self) -> Array: ...
