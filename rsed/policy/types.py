"""Policy-layer protocols: structural interfaces for design policies."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from jax import Array

from rsed.types import PRNGKey
from rsed.types import SMCBelief


@runtime_checkable
class RecurrentPolicy(Protocol):
    r"""Recurrent design policy $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, h_{t-1})$.

    The carry ``h`` is an opaque per-policy state; callers treat it as
    transparent data and round-trip it through ``reset``, ``encode``, and
    ``sample``. Implementations expose both stepwise scoring (``log_prob``,
    ``sample_and_log_prob``) and full-trajectory scoring
    (``pathwise_log_prob``, ``pathwise_hidden``).
    """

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
class PooledPolicy(Protocol):
    r"""Permutation-invariant deep-set design policy
    $\pi_\phi(\xi_t \mid \{(\xi_k, x_{k+1})\}_{k<t})$.

    Stateless across timesteps: the policy reads the full cached history at
    every call rather than maintaining a recurrent carry. The ``mask``
    selects which ``(design, observation)`` pairs are valid (1.0) vs
    padding (0.0). Sampling/scoring methods return a leading ``None`` slot
    in their tuples to mirror the ``RecurrentPolicy`` carry interface.
    """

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
    r"""Belief-conditioned design policy $\pi_\phi(\xi_t \mid b_t, x_t)$.

    The belief $b_t$ is the particle posterior over $\theta$ after
    incorporating observations up to $x_t$. Because the BA-MDP transition
    depends on $x_t$ alongside $\theta$, the policy also conditions on the
    current observation. Stateless wrt. the policy's internal carry:
    the belief and the observation are the memory.
    """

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
