from __future__ import annotations

from copy import deepcopy
from typing import Callable, List, Sequence

import flax.linen as nn
from jax import Array
from jax import numpy as jnp

from rsed.inference.utils import weighted_mean, weighted_quantiles, weighted_variance
from rsed.types import Carry


class HistoryEncoder(nn.Module):
    feature_fn: Callable
    hidden_sizes: Sequence[int]
    num_cells: int

    @nn.compact
    def __call__(
        self, carry: tuple[Array, ...], observation: Array, design: Array
    ) -> tuple[List[Carry], Array]:

        y = self.feature_fn(observation)
        for size in self.hidden_sizes:
            y = nn.relu(nn.Dense(size)(y))

        next_carry = deepcopy(carry)
        for k, size in enumerate(self.num_cells):
            next_carry[k], y = nn.GRUCell(size)(carry[k], y)

        return next_carry, y

    def reset(self, batch_size: int) -> List[Carry]:
        return [jnp.zeros((batch_size, size)) for size in self.num_cells]

    @property
    def dim(self):
        return self.num_cells[-1]


class MLP(nn.Module):
    hidden_sizes: Sequence[int]
    output_dim: int

    @nn.compact
    def __call__(self, x: Array) -> Array:
        for size in self.hidden_sizes:
            x = nn.relu(nn.Dense(size)(x))
        return nn.Dense(self.output_dim)(x)


class GaussDecoder(nn.Module):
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
        seeds = jnp.broadcast_to(
            seeds[None, ...], (batch_size, self.num_seeds, self.hidden_dim)
        )

        return MultiheadAttentionBlock(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            mlp_hidden=self.mlp_hidden,
        )(seeds, x)


class BeliefEncoder(nn.Module):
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

        # compute summary statistics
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
