"""
Shared function-approximation blocks used by the policy, critic, and
inference packages: generic trunks and the pooled history encoder.

This module must not import from other ``robayesed`` packages at runtime:
``robayesed.inference`` (via the learned-proposal blocks) and ``robayesed.envs``
both import from here, so a top-level import in either direction is
circular.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Callable
from typing import Sequence

import jax.numpy as jnp
from flax import nnx
from jax import Array

if TYPE_CHECKING:
    from robayesed.types import Tokenizer


class MLP(nnx.Module):
    """Feed-forward network with configurable hidden activations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: Sequence[int],
        output_dim: int,
        *,
        activation: Callable[[Array], Array] = nnx.relu,
        rngs: nnx.Rngs,
    ):
        """Build the dense stack.

        Args:
            input_dim: int
                Input feature dimensionality.
            hidden_dim: Sequence[int]
                Widths of the hidden layers.
            output_dim: int
                Width of the output layer.
            activation: Callable
                Hidden-layer activation, defaulting to ReLU.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        hidden = []
        d = input_dim
        for h in hidden_dim:
            hidden.append(nnx.Linear(d, h, rngs=rngs))
            d = h

        self.hidden = nnx.List(hidden)
        self.head = nnx.Linear(d, output_dim, rngs=rngs)
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        """Forward pass.

        Args:
            x: Array
                Input of shape (..., input_dim).

        Returns:
            Array
                Output of shape (..., output_dim).
        """
        # Older serialized networks have no activation attribute.
        activation = getattr(self, "activation", nnx.relu)
        for layer in self.hidden:
            x = activation(layer(x))
        return self.head(x)


class PoolingEncoder(nnx.Module):
    """Permutation-invariant deep-set reducer over a weighted token set."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        hidden_dim: Sequence[int],
        pooling_dim: int,
        *,
        activation: Callable[[Array], Array] = nnx.relu,
        rngs: nnx.Rngs,
    ):
        """Build the per-token MLP.

        Args:
            tokenizer: Tokenizer
                Produces ``(tokens, log_weights)`` and its width ``raw_dim``.
            hidden_dim: Sequence[int]
                Widths of the per-token MLP's hidden layers.
            pooling_dim: int
                Width of the per-token output and the pooled vector.
            activation: Callable
                Per-token hidden-layer activation, defaulting to ReLU.
            rngs: nnx.Rngs
                Parameter RNG keys.
        """
        self.tokenizer = tokenizer
        self.pooling_dim = int(pooling_dim)
        self.encoder = MLP(
            input_dim=tokenizer.raw_dim,
            hidden_dim=hidden_dim,
            output_dim=pooling_dim,
            activation=activation,
            rngs=rngs,
        )

    def __call__(self, *raw: Array | None) -> Array:
        """Encode and weight-pool a batch of token sets.

        Args:
            *raw: Array | None
                The tokenizer's raw inputs (``observations, designs, mask``
                for the history tokenizers).

        Returns:
            Array
                Weight-pooled encoding, shape ``(..., num_weights * pooling_dim)``.
        """
        tokens, log_weights = self.tokenizer(*raw)
        tokens = jnp.where(jnp.isfinite(log_weights).any(axis=-1, keepdims=True), tokens, 0.0)
        weights = jnp.exp(log_weights)  # (..., M, K)
        pooled = jnp.einsum("...mp,...mk->...kp", self.encoder(tokens), weights)
        return pooled.reshape(pooled.shape[:-2] + (-1,))

    def prefix(self, observations: Array, designs: Array) -> Array:
        """Pooled encodings of every history prefix in one pass.

        Args:
            observations: Array
                Observation cache; the shape follows the tokenizer.
            designs: Array
                Design cache, shape ``(..., T, design_dim)``.

        Returns:
            Array
                Prefix encodings, shape ``(..., T, pooling_dim)``.
        """
        ones = jnp.ones(designs.shape[:-1], designs.dtype)
        tokens, _ = self.tokenizer(observations, designs, ones)
        return jnp.cumsum(self.encoder(tokens), axis=-2)

    @property
    def dim(self) -> int:
        return self.tokenizer.num_weights * self.pooling_dim
