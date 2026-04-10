from __future__ import annotations

from copy import deepcopy
from typing import Callable, List, Sequence

import flax.linen as nn
from jax import Array
from jax import numpy as jnp

from rsed.inference.utils import weighted_mean, weighted_quantiles, weighted_variance
from rsed.types import Carry


class HistoryEncoder(nn.Module):
    """Recurrent encoder that summarises a history of observations and designs.

    Processes each (observation, design) pair through a feed-forward feature
    network followed by one or more GRU cells, producing an updated carry and
    a hidden state vector.

    Attributes:
        feature_fn (Callable): maps raw observations to a feature vector.
        hidden_sizes (Sequence[int]): widths of the feed-forward layers.
        cell_sizes (int): hidden sizes of the GRU cells.
    """

    feature_fn: Callable
    hidden_sizes: Sequence[int]
    cell_sizes: int

    @nn.compact
    def __call__(self, carry: tuple[Array, ...], observation: Array, design: Array) -> tuple[List[Carry], Array]:
        y = self.feature_fn(observation)
        for size in self.hidden_sizes:
            y = nn.relu(nn.Dense(size)(y))

        next_carry = deepcopy(carry)
        for k, size in enumerate(self.cell_sizes):
            next_carry[k], y = nn.GRUCell(size)(carry[k], y)

        return next_carry, y

    def reset(self, batch_size: int) -> List[Carry]:
        """Return a zero-initialised carry for the given batch size."""
        return [jnp.zeros((batch_size, size)) for size in self.cell_sizes]

    @property
    def dim(self):
        return self.cell_sizes[-1]


class MLP(nn.Module):
    """Feed-forward network with ReLU activations.

    Attributes:
        hidden_sizes (Sequence[int]): widths of the hidden layers.
        output_dim (int): width of the output layer.
    """

    hidden_sizes: Sequence[int]
    output_dim: int

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for size in self.hidden_sizes:
            x = nn.relu(nn.Dense(size)(x))
        return nn.Dense(self.output_dim)(x)


class GaussDecoder(nn.Module):
    """Gaussian decoder that maps a hidden state to a mean and a learned log-std.

    Attributes:
        hidden_sizes (Sequence[int]): widths of the hidden layers.
        output_dim (int): dimensionality of the output distribution.
        init_log_std (Callable): initialiser for the log-std parameter.
    """

    hidden_sizes: Sequence[int]
    output_dim: int
    init_log_std: Callable = nn.initializers.ones

    @nn.compact
    def __call__(self, x: Array) -> tuple[Array, Array]:
        log_std = self.param("log_std", self.init_log_std, self.output_dim)

        for size in self.hidden_sizes:
            x = nn.relu(nn.Dense(size)(x))
        y = nn.Dense(self.output_dim)(x)

        return y, log_std

    @property
    def dim(self) -> int:
        return self.output_dim

    @staticmethod
    def entropy(self, log_std: Array) -> Array:
        log_2pi = jnp.log(2.0 * jnp.pi)
        return 0.5 * self.dim * (1.0 + log_2pi) + jnp.sum(log_std, axis=-1)


class MultiheadAttentionBlock(nn.Module):
    """Single cross-attention block with a residual MLP and layer normalisation.

    Attributes:
        hidden_dim (int): feature dimension for queries, keys, and values.
        num_heads (int): number of attention heads.
        mlp_hidden (Sequence[int]): widths of the residual MLP hidden layers.
    """

    hidden_dim: int
    num_heads: int
    mlp_hidden: Sequence[int]

    @nn.compact
    def __call__(self, query: Array, key_value: Array) -> Array:
        attention = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.hidden_dim,
            out_features=self.hidden_dim,
            deterministic=True,
        )(query, key_value)
        x = nn.LayerNorm()(query + attention)
        y = MLP(self.mlp_hidden, self.hidden_dim)(x)
        return nn.LayerNorm()(x + y)


class SetAttentionBlock(nn.Module):
    """Self-attention block over a set of feature vectors.

    Attributes:
        hidden_dim (int): feature dimension.
        num_heads (int): number of attention heads.
        mlp_hidden (Sequence[int]): widths of the residual MLP hidden layers.
    """

    hidden_dim: int
    num_heads: int
    mlp_hidden: Sequence[int]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        return MultiheadAttentionBlock(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            mlp_hidden=self.mlp_hidden,
        )(x, x)


class PoolingByMultiheadAttention(nn.Module):
    """Pooling-by-multihead-attention (PMA) that compresses a set to a fixed number of seed vectors.

    Attributes:
        hidden_dim (int): feature dimension.
        num_heads (int): number of attention heads.
        num_seeds (int): number of learned seed vectors to pool into.
        mlp_hidden (Sequence[int]): widths of the residual MLP hidden layers.
    """

    hidden_dim: int
    num_heads: int
    num_seeds: int
    mlp_hidden: Sequence[int]

    @nn.compact
    def __call__(self, x: Array) -> Array:
        batch_size = x.shape[0]
        init_vecs = nn.initializers.normal(stddev=0.02)
        seeds = self.param(
            "seed_vectors",
            init_vecs,
            (self.num_seeds, self.hidden_dim),
        )
        seeds = jnp.broadcast_to(seeds[None, ...], (batch_size, self.num_seeds, self.hidden_dim))

        return MultiheadAttentionBlock(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            mlp_hidden=self.mlp_hidden,
        )(seeds, x)


class BeliefEncoder(nn.Module):
    """Set-transformer encoder for SMC belief states.

    Encodes a weighted particle cloud into a fixed-size vector by stacking
    set-attention blocks, pooling with PMA, and concatenating weighted summary
    statistics (mean, variance, quantiles) under both the alpha-tilted and
    nominal weight measures.

    Attributes:
        feature_fn (Callable): maps raw particles to a feature matrix.
        hidden_dim (int): feature dimension throughout the transformer.
        num_heads (int): number of attention heads.
        num_seeds (int): number of PMA seed vectors.
        num_blocks (int): number of set-attention blocks.
        mlp_hidden (Sequence[int]): widths of the residual MLP hidden layers.
        output_dim (int): dimensionality of the output encoding.
    """

    feature_fn: Callable
    hidden_dim: int
    num_heads: int
    num_seeds: int
    num_blocks: int
    mlp_hidden: Sequence[int]
    output_dim: int

    @nn.compact
    def __call__(
        self,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array:
        x = self.feature_fn(particles)
        for _ in range(self.num_blocks):
            x = SetAttentionBlock(
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                mlp_hidden=self.mlp_hidden,
            )(x)

        pooled = PoolingByMultiheadAttention(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_seeds=self.num_seeds,
            mlp_hidden=self.mlp_hidden,
        )(x)
        pooled = pooled.reshape((pooled.shape[0], -1))

        alpha_pool = jnp.einsum("bmd,bm->bd", x, alpha_weights)
        nominal_pool = jnp.einsum("bmd,bm->bd", x, nominal_weights)

        alpha_mean = weighted_mean(particles, alpha_weights)
        nominal_mean = weighted_mean(particles, nominal_weights)
        alpha_var = weighted_variance(particles, alpha_weights)
        nominal_var = weighted_variance(particles, nominal_weights)

        quantiles = jnp.array([0.1, 0.25, 0.5, 0.75, 0.9])
        alpha_q = weighted_quantiles(particles, alpha_weights, quantiles)
        nominal_q = weighted_quantiles(particles, nominal_weights, quantiles)

        summary = jnp.concatenate(
            [
                alpha_mean,
                nominal_mean,
                alpha_var,
                nominal_var,
                alpha_q.reshape((alpha_q.shape[0], -1)),
                nominal_q.reshape((nominal_q.shape[0], -1)),
            ],
            axis=-1,
        )

        encoding = jnp.concatenate([alpha_pool, nominal_pool, summary], axis=-1)
        return MLP(self.mlp_hidden, self.output_dim)(encoding)
