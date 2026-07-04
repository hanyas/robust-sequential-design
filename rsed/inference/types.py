"""Inference-side types: MCMC move kernels and their trainable variant."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from jax import Array

from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


@runtime_checkable
class Kernel(Protocol):
    """An MCMC move kernel that refreshes particles after resampling."""

    name: str

    def apply(
        self,
        rng_key: Array,
        alpha: float,
        prior: Prior,
        likelihood: Likelihood,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]: ...


@runtime_checkable
class TrainableKernel(Kernel, Protocol):
    """A move kernel with trainable parameters fitted from filter output.

    Extends :class:`Kernel` with the live module a training loop builds
    an optimiser against. The fitting step itself is a free ``train_...``
    function dispatched on the concrete kernel type, mirroring the
    policy trainers. Implementations own their module and present its
    current parameters whenever the kernel crosses a jit boundary, so
    consumers never hold stale parameter snapshots.
    """

    @property
    def module(self) -> Any: ...
