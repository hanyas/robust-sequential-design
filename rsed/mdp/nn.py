"""
NNX neural network primitives for the MDP SAC stack.
"""

from __future__ import annotations

from typing import Sequence

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array


class MLP(nnx.Module):
    """Feed-forward network with ReLU activations."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: Sequence[int],
        out_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Build the dense stack.

        Args:
            in_dim: int
                Input feature dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the hidden layers.
            out_dim: int
                Width of the output layer.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = in_dim
        for h in hidden_sizes:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head = nnx.Linear(d, out_dim, rngs=rngs)

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., in_dim).

        Returns:
            Array
                Output of shape (..., out_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        return self.head(x)


class GaussDecoder(nnx.Module):
    """Maps a hidden state to a Gaussian (mean, log_std) via two linear heads."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: Sequence[int],
        out_dim: int,
        *,
        init_log_std: float = 1.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
        rngs: nnx.Rngs,
    ):
        """Build the dense trunk and the mean/log-std linear heads.

        Args:
            in_dim: int
                Input feature dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the trunk's hidden layers.
            out_dim: int
                Dimensionality of the Gaussian.
            init_log_std: float
                Constant bias added to the log-std head (before clipping).
            min_log_std: float
                Lower clamp applied to the log-std.
            max_log_std: float
                Upper clamp applied to the log-std.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = in_dim
        for h in hidden_sizes:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head_mean = nnx.Linear(d, out_dim, rngs=rngs)
        self.head_log_std = nnx.Linear(d, out_dim, rngs=rngs)
        self.init_log_std = float(init_log_std)
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.out_dim = out_dim

    def __call__(self, x: Array) -> tuple[Array, Array]:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., in_dim).

        Returns:
            tuple[Array, Array]
                (mean, log_std), each of shape (..., out_dim).
        """
        for layer in self.hidden:
            x = nnx.relu(layer(x))
        mean = self.head_mean(x)
        log_std = jnp.clip(
            self.head_log_std(x) + self.init_log_std,
            self.min_log_std,
            self.max_log_std,
        )
        return mean, log_std

    @property
    def dim(self) -> int:
        return self.out_dim


class HistoryEncoder(nnx.Module):
    """Recurrent encoder over (observation, design) pairs.

    At each step the observation is concatenated with the previous design,
    passed through a dense stack, then through a stack of GRU cells.
    """

    def __init__(
        self,
        obs_dim: int,
        design_dim: int,
        hidden_sizes: Sequence[int],
        cell_sizes: Sequence[int],
        *,
        rngs: nnx.Rngs,
    ):
        """Build the dense pre-projection and the GRU cell stack.

        Args:
            obs_dim: int
                Observation dimensionality.
            design_dim: int
                Design dimensionality.
            hidden_sizes: Sequence[int]
                Widths of the pre-GRU dense stack.
            cell_sizes: Sequence[int]
                Hidden widths of the stacked GRU cells.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.cell_sizes = tuple(cell_sizes)

        dense = []
        d = obs_dim + design_dim
        for h in hidden_sizes:
            dense.append(nnx.Linear(d, h, rngs=rngs))
            d = h
        self.dense = nnx.List(dense)

        gru = []
        for size in cell_sizes:
            gru.append(nnx.GRUCell(d, size, rngs=rngs))
            d = size
        self.gru = nnx.List(gru)

    def __call__(
        self,
        carry: list[Array],
        observation: Array,
        design: Array,
    ) -> tuple[list[Array], Array]:
        """Advance the recurrent state by one step.

        Args:
            carry: list[Array]
                Per-cell GRU carry, one array per entry in `cell_sizes`.
            observation: Array
                Observation at the current step, shape (..., obs_dim).
            design: Array
                Previous design, shape (..., design_dim).

        Returns:
            tuple[list[Array], Array]
                (next_carry, hidden_output). The hidden output has shape
                (..., cell_sizes[-1]).
        """
        y = jnp.concatenate([observation, design], axis=-1)
        for layer in self.dense:
            y = nnx.relu(layer(y))

        next_carry = []
        for cell, c in zip(self.gru, carry):
            new_c, y = cell(c, y)
            next_carry.append(new_c)
        return next_carry, y

    def reset(self, batch_size: int) -> list[Array]:
        """Return a zero-initialised carry for the given batch size.

        Args:
            batch_size: int
                Number of parallel sequences.

        Returns:
            list[Array]
                Zero-initialised GRU carry states.
        """
        return [jnp.zeros((batch_size, size)) for size in self.cell_sizes]

    def pathwise(
        self,
        observations: Array,
        designs: Array,
    ) -> Array:
        """Scan the encoder over a trajectory.

        Uses `jax.checkpoint` on the per-step scan body so that activations
        are rematerialised in the backward pass, bounding encoder memory to
        O(1) per step instead of O(T).

        Args:
            observations: Array
                Observations, shape (T, N, obs_dim).
            designs: Array
                Previous designs, shape (T, N, design_dim).

        Returns:
            Array
                Per-step hidden outputs, shape (T, N, cell_sizes[-1]).
        """
        batch_size = observations.shape[1]
        init_carry = self.reset(batch_size)

        @jax.checkpoint
        def step(carry, args):
            obs, des = args
            next_carry, hidden = self(carry, obs, des)
            return next_carry, hidden

        _, hiddens = jax.lax.scan(step, init_carry, (observations, designs))
        return hiddens

    @property
    def dim(self) -> int:
        return self.cell_sizes[-1]
