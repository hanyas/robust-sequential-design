"""Policy-layer protocols: structural interfaces for design policies."""

from __future__ import annotations

from typing import Any
from typing import Protocol
from typing import runtime_checkable

from jax import Array

from robayesed.types import SMCBelief


@runtime_checkable
class RecurrentPolicy(Protocol):
    r"""Recurrent design policy $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, h_{t-1})$."""

    @property
    def dim(self) -> int: ...

    def reset(self, batch_size: int) -> Any: ...

    def encode(
        self,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def encode_pathwise(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...

    def sample(
        self,
        rng_key: Array,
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
        rng_key: Array,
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


@runtime_checkable
class SetPolicy(Protocol):
    r"""Belief-conditioned design policy $\pi_\phi(\xi_t \mid b_t, x_t)$."""

    @property
    def dim(self) -> int: ...

    def reset(self, batch_size: int) -> Any: ...

    def sample(
        self,
        rng_key: Array,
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
        rng_key: Array,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array, Array]: ...

    def mean(
        self,
        belief: SMCBelief,
        observation: Array,
    ) -> Array: ...

    def entropy(self) -> Array: ...
