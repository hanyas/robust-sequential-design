"""
Gaussian design decoders mapping encoder features to design
distributions.
"""

from __future__ import annotations

from typing import Sequence

from flax import nnx
from jax import Array
import jax.numpy as jnp


class GaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian with a state-independent log-std."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk, the mean head, and the log-std parameterisation.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the trunk's hidden layers.
            output_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Initial value of ``log_std``. For state-dependent mode
                this is used as the bias initialisation of the log-std head.
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, output_dim, rngs=rngs)
        self.log_std = nnx.Param(jnp.full((output_dim,), float(init_log_std)))

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.input_dim = input_dim
        self.output_dim = output_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., output_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)

        log_std = jnp.clip(self.log_std.value, self.min_log_std, self.max_log_std)
        log_std = jnp.broadcast_to(log_std, mean.shape)
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.output_dim


class MultiHeadGaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian with a state-dependent log-std."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        init_log_std: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk and the (mean, log-std) heads.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the trunk's hidden layers.
            output_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Bias initialisation for the log-std head.
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, output_dim, rngs=rngs)
        self.head_log_std = nnx.Linear(
            in_features=d,
            out_features=output_dim,
            bias_init=nnx.initializers.constant(float(init_log_std)),
            rngs=rngs,
        )

        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.input_dim = input_dim
        self.output_dim = output_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., output_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)
        log_std = jnp.clip(self.head_log_std(x), self.min_log_std, self.max_log_std)
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.output_dim
