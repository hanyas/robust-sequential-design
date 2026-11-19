"""Inference-side types: MCMC move kernels and their trainable variant."""

from __future__ import annotations

from typing import Any
from typing import Protocol
from typing import runtime_checkable

from jax import Array

from robayesed.objectives import Objective
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief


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
        *,
        objective: Objective = "sibson",
    ) -> tuple[SMCBelief, Array]:
        """Move the particles under the alpha-tilted target and return the mean acceptance rate."""
        ...


@runtime_checkable
class TrainableKernel(Kernel, Protocol):
    """A move kernel with trainable parameters fitted from filter output."""

    @property
    def module(self) -> Any:
        """Live trainable module behind the kernel."""
        ...
